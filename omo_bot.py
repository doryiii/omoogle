#!/usr/bin/env python3
"""Discord slash-command bot for YouTube channel semantic video search."""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import logging
import os
import re
from pathlib import Path
import threading
from typing import Literal

import discord
from discord import app_commands

from channel_config import (
    DISCORD_TOKEN_ENV,
    SLASH_COMMAND_DESCRIPTION,
    SLASH_COMMAND_NAME,
)
from omo_index import DEFAULT_MIN_SIMILARITY, OmoHybridSearchEngine
from omo_media import (
    ServiceConfig,
    add_service_cli_args,
    normalize_http_endpoint,
    parse_service_config_or_error,
)
from sync_channel import DEFAULT_PROD_DB, run_sync_cycle

SYNC_INTERVAL_HOURS = 12.0
SYNC_INTERVAL_SECONDS = SYNC_INTERVAL_HOURS * 3600.0
MAX_RESULTS_COUNT = 4
DISCORD_MAX_CHARS = 1950
MAX_CONCURRENT_SEARCHES = 4
SEARCH_TIMEOUT_SECONDS = 15.0
NO_MENTIONS = discord.AllowedMentions.none()

log = logging.getLogger("omo_bot")

SAFE_YT_URL_RE = re.compile(r"^https://youtu\.be/[A-Za-z0-9_-]{11}(?:\?t=[0-9]{1,6})?\Z")
ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CONTROL_AND_BIDI_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]+")
URL_SCHEME_DEFANG_RE = re.compile(r"(?i)\b(https?://|steam://|discord://|mailto:|tel:)")
INVITE_DEFANG_RE = re.compile(r"(?i)\b(discord\.gg|discord(?:app)?\.com/invite|discord\.gift)/")
INLINE_MD_ESCAPE_RE = re.compile(r"([\\*_~`|\[\]])")
LINK_LABEL_MD_ESCAPE_RE = re.compile(r"([\\*_~`|])")

SCOPE_TO_KINDS: dict[str, set[str] | None] = {
    "all": None,
    "shorts": {"short"},
    "videos": {"video"},
    "streams": {"stream"},
}


def _defang_links(text: str) -> str:
  defanged = URL_SCHEME_DEFANG_RE.sub(lambda m: f"{m.group(1)}\u200b", text)
  return INVITE_DEFANG_RE.sub(lambda m: f"{m.group(1)}/\u200b", defanged)


def _clean_inline_base(raw: str, max_len: int) -> str:
  cleaned = CONTROL_AND_BIDI_RE.sub(" ", str(raw or ""))
  cleaned = re.sub(r"\s+", " ", cleaned).strip()
  if len(cleaned) > max_len:
    cleaned = cleaned[:max_len - 3].rstrip() + "..."
  return cleaned


def _safe_code_span_text(raw: str, max_len: int = 120) -> str:
  """Sanitizes text placed inside a single-backtick Discord inline code span."""
  cleaned = _clean_inline_base(str(raw or "").replace("`", "ˋ"), max_len=max_len)
  if not cleaned:
    return " "
  return _defang_links(discord.utils.escape_mentions(cleaned))


def _safe_inline_text(raw: str, max_len: int = 160, *, for_link_label: bool = False) -> str:
  """
    Strips control/bidi/line-break chars, escapes Discord markdown/mentions in one pass, and
    defangs embedded URLs/invites. When `for_link_label=True`, converts ASCII `[` / `]` to
    `［` / `］` so `[tag]` in titles never breaks Discord's `[**label**](url)` masked-link parser.
    """
  cleaned = str(raw or "")
  if for_link_label:
    cleaned = cleaned.replace("[", "［").replace("]", "］")
  cleaned = cleaned.replace("<", "‹").replace(">", "›")
  cleaned = _clean_inline_base(cleaned, max_len=max_len)
  escaped = discord.utils.escape_mentions(cleaned)
  esc_re = LINK_LABEL_MD_ESCAPE_RE if for_link_label else INLINE_MD_ESCAPE_RE
  return _defang_links(esc_re.sub(r"\\\1", escaped))


def _clean_log_text(raw: str, max_len: int = 140) -> str:
  """Strips control/ANSI/newline/bidi chars so untrusted text stays on one log line."""
  cleaned = ANSI_CSI_RE.sub("", str(raw or ""))
  cleaned = CONTROL_AND_BIDI_RE.sub(" ", cleaned)
  cleaned = re.sub(r"\s+", " ", cleaned).strip()
  return (cleaned[:max_len - 3] + "...") if len(cleaned) > max_len else cleaned


def _is_lexical_only_hit(hit: dict) -> bool:
  sim = hit.get("similarity")
  if sim is None:
    return hit.get("dense_score") in (None, 0, 0.0)
  if float(sim) <= 0.0 and hit.get("matched_field") == "fts":
    return True
  return False


def _hit_display_score(hit: dict) -> float:
  sim = hit.get("similarity")
  if sim is not None and (float(sim) > 0.0 or not _is_lexical_only_hit(hit)):
    return float(sim)
  return float(hit.get("dense_score") or hit.get("hybrid_score") or 0.0)


def format_query_log_line(user_name: str, user_id: int | str, query: str, scope: str,
                          hits: list[dict]) -> str:
  u_clean = _clean_log_text(user_name, max_len=64)
  q_clean = _clean_log_text(query, max_len=140)
  filt_part = f" (filter={scope})" if scope != "all" else ""
  valid_hits = [h for h in hits if SAFE_YT_URL_RE.match(str(h.get("url") or ""))]
  if not valid_hits:
    return f"{u_clean} ({user_id}) searched {q_clean!r}{filt_part} -> no hits"
  top = valid_hits[0]
  metric = "lexical" if _is_lexical_only_hit(top) else "cosine"
  score = _hit_display_score(top)
  return (f"{u_clean} ({user_id}) searched {q_clean!r}{filt_part} "
          f"-> {top['url']} {metric}={score:.3f}")


def _format_hit_line(hit: dict, suppress_embed: bool, *, bold_title: bool = True) -> str:
  """
    Formats a single hit as:
      [**<title>**](<link>) `<time>` - <date> <video/stream/short> *(cosine <similarity>)*
    Discord unfurls `[**title**](url)` for the #1 hit, while `[title](<url>)`
    suppresses extra embeds and unbolds titles for the 'See also' items.
    """
  title = _safe_inline_text(hit.get("title") or "Untitled", max_len=125, for_link_label=True)
  date = _safe_inline_text(hit.get("upload_date") or "", max_len=20)
  kind = hit.get("kind") if hit.get("kind") in ("video", "stream", "short") else "video"
  meta = f"{date} {kind}" if date else f"{kind}"

  ts_raw = re.sub(r"[^0-9:]", "", str(hit.get("timestamp_str") or ""))
  ts_part = f" `{ts_raw}`" if (ts_raw and re.search(r"[1-9]", ts_raw)) else ""

  url = hit["url"]
  url_target = f"<{url}>" if suppress_embed else url
  label = f"**{title}**" if bold_title else title
  linked_title = f"[{label}]({url_target})"

  score_part = ("*(lexical)*"
                if _is_lexical_only_hit(hit) else f"*(cosine {_hit_display_score(hit):.3f})*")

  return f"{linked_title}{ts_part} - {meta} {score_part}"


def format_discord_search_reply(
    query: str,
    hits: list[dict],
    scope: str = "all",
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> str:
  """
    Formats search hits cleanly for Discord:
      - #1 result is always shown (even if below `min_similarity`) using `[**title**](url)`
        so Discord unfurls one inline YouTube player.
      - Up to 3 remaining results with similarity >= `min_similarity` appear under `-# See also`
        as `-# [title](<url>) ...` subtext lines with extra embeds suppressed.
    """
  url_valid = [h for h in hits if SAFE_YT_URL_RE.match(str(h.get("url") or ""))]

  if not url_valid:
    safe_q_prose = _safe_inline_text(query, max_len=120)
    scope_note = f" (filter: {scope})" if scope != "all" else ""
    return f"No results for {safe_q_prose}{scope_note}."

  safe_q_code = _safe_code_span_text(query, max_len=120)

  top_hit = url_valid[0]
  see_also_hits = []
  for h in url_valid[1:]:
    sim = h.get("similarity")
    if sim is not None and not _is_lexical_only_hit(h) and float(sim) < min_similarity:
      continue
    see_also_hits.append(h)

  lines: list[str] = [
      f"Query: `{safe_q_code}`",
      _format_hit_line(top_hit, suppress_embed=False),
  ]

  if see_also_hits:
    header_cost = len("\n-# See also\n")
    base_len = sum(len(x) + 1 for x in lines) + header_cost
    bullets: list[str] = []
    for h in see_also_hits:
      bullet = f"-# {_format_hit_line(h, suppress_embed=True, bold_title=False)}"
      if base_len + sum(len(b) + 1 for b in bullets) + len(bullet) > DISCORD_MAX_CHARS:
        break
      bullets.append(bullet)
    if bullets:
      lines.append("")
      lines.append("-# See also")
      lines.extend(bullets)

  return "\n".join(lines)[:DISCORD_MAX_CHARS]


class OmoSearchBot(discord.Client):

  def __init__(self, engine: OmoHybridSearchEngine, services: ServiceConfig | None = None):
    super().__init__(intents=discord.Intents.none(), allowed_mentions=NO_MENTIONS)
    self.tree = app_commands.CommandTree(self)
    self.engine = engine
    self.services = services
    self._search_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT_SEARCHES,
        thread_name_prefix=f"{SLASH_COMMAND_NAME}-search",
    )
    self._sync_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix=f"{SLASH_COMMAND_NAME}-sync",
    )
    self._sync_task: asyncio.Task | None = None
    self._sync_lock = asyncio.Lock()
    self._shutdown_event = threading.Event()

  async def setup_hook(self) -> None:
    try:
      await self.tree.sync()
      log.info("Synced /%s command", SLASH_COMMAND_NAME)
    except discord.HTTPException as e:
      log.warning("Command sync failed: %s", e)

    if self.application_id:
      base_oauth = f"https://discord.com/oauth2/authorize?client_id={self.application_id}"
      log.info(
          "Guild install URL: %s&permissions=0&integration_type=0"
          "&scope=bot%%20applications.commands",
          base_oauth,
      )
      log.info(
          "User install URL:  %s&integration_type=1&scope=applications.commands",
          base_oauth,
      )

    self._sync_task = asyncio.create_task(self._periodic_sync_loop())

  async def close(self) -> None:
    self._shutdown_event.set()
    if self._sync_task is not None:
      self._sync_task.cancel()
      try:
        await self._sync_task
      except asyncio.CancelledError:
        pass
    self._search_executor.shutdown(wait=False, cancel_futures=True)
    self._sync_executor.shutdown(wait=False, cancel_futures=True)
    self.engine.evie_client.close()
    await super().close()

  async def _periodic_sync_loop(self) -> None:
    if self.services is None:
      return
    services = self.services
    await self.wait_until_ready()
    loop = asyncio.get_running_loop()
    while not self.is_closed() and not self._shutdown_event.is_set():
      await asyncio.sleep(SYNC_INTERVAL_SECONDS)
      async with self._sync_lock:
        cancelled = False
        try:
          log.info("Starting 12h sync...")
          stats = await loop.run_in_executor(
              self._sync_executor,
              lambda: run_sync_cycle(
                  services=services,
                  db_path=self.engine.db_path,
                  blocking_lock=False,
                  cancel_event=self._shutdown_event,
              ),
          )
          log.info("Sync complete: %s", stats)
        except asyncio.CancelledError:
          cancelled = True
          raise
        except Exception as e:
          log.error("Sync error (%s): %s", type(e).__name__, e)
        finally:
          if not cancelled and not self._shutdown_event.is_set():
            try:
              await asyncio.to_thread(self.engine.reload_if_changed)
            except Exception as e:
              log.error("Reload error: %s", e)


def build_bot(db_path: Path, services: ServiceConfig) -> OmoSearchBot:
  engine = OmoHybridSearchEngine(db_path=db_path, omnievie_url=services.omnievie_url)
  bot = OmoSearchBot(engine=engine, services=services)

  @bot.tree.command(name=SLASH_COMMAND_NAME, description=SLASH_COMMAND_DESCRIPTION)
  @app_commands.allowed_installs(guilds=True, users=True)
  @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
  @app_commands.describe(
      query="What to search for",
      filter="Filter by video type (default: all)",
  )
  @app_commands.checks.cooldown(4, 10.0, key=lambda i: i.user.id)
  async def omo_cmd(
      interaction: discord.Interaction,
      query: str,
      filter: Literal["all", "shorts", "videos", "streams"] = "all",
  ) -> None:
    trimmed_q = (query or "").strip()
    if not trimmed_q:
      try:
        await interaction.response.send_message(
            "Please enter a search query.",
            ephemeral=True,
            allowed_mentions=NO_MENTIONS,
        )
      except discord.HTTPException:
        pass
      return

    try:
      await interaction.response.defer()
    except discord.HTTPException:
      return

    hits: list[dict] = []
    search_failed = False
    try:
      allowed_kinds = SCOPE_TO_KINDS.get(filter)
      loop = asyncio.get_running_loop()
      hits = await asyncio.wait_for(
          loop.run_in_executor(
              bot._search_executor,
              lambda: bot.engine.search(
                  trimmed_q,
                  n=MAX_RESULTS_COUNT,
                  allowed_kinds=allowed_kinds,
                  max_per_video=1,
              ),
          ),
          timeout=SEARCH_TIMEOUT_SECONDS,
      )
      log.info(
          "%s",
          format_query_log_line(str(interaction.user), interaction.user.id, trimmed_q, filter,
                                hits))
      msg = format_discord_search_reply(trimmed_q, hits, scope=filter)
    except Exception as e:
      search_failed = True
      log.error("Query error (%s): %s", type(e).__name__, e)
      msg = "Search is temporarily unavailable. Try again in a moment."

    try:
      await interaction.followup.send(
          msg,
          allowed_mentions=NO_MENTIONS,
          suppress_embeds=(search_failed or len(hits) == 0),
      )
    except discord.HTTPException as e:
      log.warning("followup.send failed: %s", e)

  @bot.tree.error
  async def on_app_command_error(interaction: discord.Interaction,
                                 error: app_commands.AppCommandError) -> None:
    if isinstance(error, app_commands.CommandOnCooldown):
      msg = f"Slow down — try again in {error.retry_after:.1f}s."
    else:
      log.error("AppCommandError: %s: %s", type(error).__name__, error)
      msg = "Search is temporarily unavailable. Try again in a moment."
    try:
      if not interaction.response.is_done():
        await interaction.response.send_message(msg, ephemeral=True, allowed_mentions=NO_MENTIONS)
      else:
        await interaction.followup.send(msg, ephemeral=True, allowed_mentions=NO_MENTIONS)
    except discord.HTTPException:
      pass

  return bot


def _load_bot_token(token_file: str) -> str:
  if token_file:
    return Path(token_file).read_text(encoding="utf-8").strip()
  return os.environ.get(DISCORD_TOKEN_ENV, "").strip()


def main():
  parser = argparse.ArgumentParser(description=f"Discord /{SLASH_COMMAND_NAME} video search bot.")
  parser.add_argument(
      "--token-file",
      default="",
      help=f"Discord bot token file (or set {DISCORD_TOKEN_ENV})",
  )
  parser.add_argument("--db", default=str(DEFAULT_PROD_DB), help="SQLite search DB path")
  parser.add_argument("--cli-query",
                      default="",
                      help="Run a one-shot query and print the Discord reply")
  parser.add_argument("--cli-filter", default="all", choices=list(SCOPE_TO_KINDS.keys()))
  add_service_cli_args(parser)
  args = parser.parse_args()

  db_p = Path(args.db)
  if args.cli_query:
    if not (args.omnievie_url or "").strip():
      parser.error("--omnievie-url is required with --cli-query")
    try:
      omnievie_url = normalize_http_endpoint(args.omnievie_url, "--omnievie-url")
    except ValueError as e:
      parser.error(str(e))
    discord.utils.setup_logging()
    engine = OmoHybridSearchEngine(db_path=db_p, omnievie_url=omnievie_url)
    try:
      hits = engine.search(
          args.cli_query,
          n=MAX_RESULTS_COUNT,
          allowed_kinds=SCOPE_TO_KINDS[args.cli_filter],
          max_per_video=1,
      )
      print(format_discord_search_reply(args.cli_query, hits, scope=args.cli_filter))
    finally:
      engine.evie_client.close()
    return

  services = parse_service_config_or_error(parser, args)
  token = _load_bot_token(args.token_file)
  if not token:
    raise SystemExit(f"Discord token required (set {DISCORD_TOKEN_ENV} or pass --token-file)")

  discord.utils.setup_logging()
  bot = build_bot(db_path=db_p, services=services)
  bot.run(token, log_handler=None)


if __name__ == "__main__":
  main()
