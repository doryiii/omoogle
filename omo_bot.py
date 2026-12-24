#!/usr/bin/env python3
"""
Standalone minimal-permission Discord bot for @omoimei semantic video search (OmniEVIE-4B).

Permissions & Security:
  - Uses ONLY slash commands (`/omo`) via `discord.app_commands`.
  - Zero gateway intents (`discord.Intents.none()`) and `permissions=0`.
  - Suppresses all Discord mentions (`AllowedMentions.none()`), neutralizes markdown/masked-link/
    bidi/URL injection in echoed text, validates emitted YouTube URLs against a strict regex,
    throttles concurrent searches with a semaphore + per-user cooldown, and enforces Discord's
    2000-character reply limit.
  - Runs a fixed 12-hour background sync loop on a dedicated 1-worker executor so sync work
    never starves interactive `/omo` slash-command threads.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import os
import re
import time
from pathlib import Path
from typing import Literal

import discord
from discord import app_commands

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

SAFE_YT_URL_RE = re.compile(r"^https://youtu\.be/[A-Za-z0-9_-]{11}(?:\?t=[0-9]{1,6})?$")
ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CONTROL_AND_BIDI_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]+")
URL_SCHEME_DEFANG_RE = re.compile(r"(?i)\b(https?|steam|discord)://")
INVITE_DEFANG_RE = re.compile(r"(?i)\b(discord\.gg|discordapp\.com/invite)/")
UNESCAPED_BRACKET_RE = re.compile(r"(?<!\\)([\[\]])")

SCOPE_TO_KINDS: dict[str, set[str] | None] = {
    "all": None,
    "shorts": {"short"},
    "videos": {"video"},
    "streams": {"stream"},
}


def _safe_inline_text(raw: str, max_len: int = 160, *, for_link_label: bool = False) -> str:
    """
    Strips control/bidi/line-break chars, escapes Discord markdown/mentions, and defangs
    embedded URLs/invites. When `for_link_label=True`, converts ASCII `[` / `]` to `［` / `］`
    so `[tag]` in titles never breaks Discord's `[**label**](url)` masked-link parser.
    """
    cleaned = CONTROL_AND_BIDI_RE.sub(" ", str(raw or ""))
    if for_link_label:
        cleaned = cleaned.replace("[", "［").replace("]", "］")
    cleaned = cleaned.replace("<", "‹").replace(">", "›")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    escaped = discord.utils.escape_markdown(discord.utils.escape_mentions(cleaned), ignore_links=False)
    if not for_link_label:
        escaped = UNESCAPED_BRACKET_RE.sub(r"\\\1", escaped)
    escaped = URL_SCHEME_DEFANG_RE.sub(lambda m: f"{m.group(1)}://\u200b", escaped)
    escaped = INVITE_DEFANG_RE.sub(lambda m: f"{m.group(1)}/\u200b", escaped)
    return escaped


def _clean_log_text(raw: str, max_len: int = 140) -> str:
    """Strips control/ANSI/newline/bidi chars so untrusted user/query text stays on one clean log line."""
    cleaned = ANSI_CSI_RE.sub("", str(raw or ""))
    cleaned = CONTROL_AND_BIDI_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (cleaned[: max_len - 3] + "...") if len(cleaned) > max_len else cleaned


def _hit_display_score(hit: dict) -> float:
    sim = float(hit.get("similarity") or 0.0)
    if sim <= 0.0:
        sim = float(hit.get("dense_score") or hit.get("hybrid_score") or 0.0)
    return sim


def format_query_log_line(user_name: str, user_id: int | str, query: str, scope: str, hits: list[dict]) -> str:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    u_clean = _clean_log_text(user_name, max_len=64)
    q_clean = _clean_log_text(query, max_len=140)
    filt_part = f" (filter={scope})" if scope != "all" else ""
    valid_hits = [h for h in hits if SAFE_YT_URL_RE.match(str(h.get("url") or ""))]
    if not valid_hits:
        return f"[omo-bot] {ts} | {u_clean} ({user_id}) searched {q_clean!r}{filt_part} -> no hits"
    top = valid_hits[0]
    t_clean = _clean_log_text(top.get("title") or "Untitled", max_len=90)
    score = _hit_display_score(top)
    return (
        f"[omo-bot] {ts} | {u_clean} ({user_id}) searched {q_clean!r}{filt_part} "
        f"-> {t_clean!r} ({top['url']}) cosine={score:.3f}"
    )


def _format_hit_line(hit: dict, suppress_embed: bool) -> str:
    """
    Formats a single hit as:
      [**<title>**](<link>) (<date> <video/stream/short>) @ `<time>` *(cosine <similarity>)*
    Discord unfurls `[**title**](url)` for the #1 hit, while `[**title**](<url>)`
    suppresses extra embeds for the 'See also' items.
    """
    title = _safe_inline_text(hit.get("title") or "Untitled", max_len=125, for_link_label=True)
    date = _safe_inline_text(hit.get("upload_date") or "", max_len=20)
    kind = hit.get("kind") if hit.get("kind") in ("video", "stream", "short") else "video"
    meta_paren = f"({date} {kind})" if date else f"({kind})"

    ts_raw = re.sub(r"[^0-9:]", "", str(hit.get("timestamp_str") or "")) or "00:00"
    ts_part = f" @ `{ts_raw}`"

    url = hit["url"]
    url_target = f"<{url}>" if suppress_embed else url
    linked_title = f"[**{title}**]({url_target})"

    score_part = f"*(cosine {_hit_display_score(hit):.3f})*"

    return f"{linked_title} {meta_paren}{ts_part} {score_part}"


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
        with `[**title**](<url>)` so extra embeds are suppressed.
    """
    safe_q = _safe_inline_text(query, max_len=120)
    url_valid = [h for h in hits if SAFE_YT_URL_RE.match(str(h.get("url") or ""))]

    if not url_valid:
        scope_note = f" (filter: {scope})" if scope != "all" else ""
        return f"No matching @omoimei clips found for {safe_q}{scope_note}."

    top_hit = url_valid[0]
    see_also_hits = []
    for h in url_valid[1:]:
        if "similarity" in h:
            sim = float(h.get("similarity") or 0.0)
            if sim > 0.0 and sim < min_similarity:
                continue
        see_also_hits.append(h)

    lines: list[str] = [_format_hit_line(top_hit, suppress_embed=False)]

    if see_also_hits:
        lines.append("")
        lines.append("-# See also")
        for h in see_also_hits:
            bullet = f"- {_format_hit_line(h, suppress_embed=True)}"
            if sum(len(x) + 1 for x in lines) + len(bullet) > DISCORD_MAX_CHARS:
                break
            lines.append(bullet)

    return "\n".join(lines)[:DISCORD_MAX_CHARS]


class OmoSearchBot(discord.Client):
    def __init__(self, engine: OmoHybridSearchEngine, services: ServiceConfig | None = None):
        super().__init__(intents=discord.Intents.none(), allowed_mentions=NO_MENTIONS)
        self.tree = app_commands.CommandTree(self)
        self.engine = engine
        self.services = services
        self.search_semaphore = asyncio.Semaphore(MAX_CONCURRENT_SEARCHES)
        self._sync_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="omo-sync")
        self._sync_task: asyncio.Task | None = None
        self._sync_lock = asyncio.Lock()

    async def setup_hook(self) -> None:
        try:
            await self.tree.sync()
            print("[omo-bot] Synced global /omo slash command", flush=True)
        except discord.HTTPException as e:
            print(f"[omo-bot] WARNING: slash command sync failed ({e}); existing global commands remain active", flush=True)

        if self.application_id:
            invite_url = (
                f"https://discord.com/oauth2/authorize?client_id={self.application_id}"
                f"&permissions=0&scope=bot%20applications.commands"
            )
            print(f"[omo-bot] Minimal-permission OAuth2 Invite URL:\n  {invite_url}", flush=True)

        self._sync_task = asyncio.create_task(self._periodic_sync_loop())

    async def close(self) -> None:
        if self._sync_task is not None:
            self._sync_task.cancel()
            try:
                await self._sync_task
            except asyncio.CancelledError:
                pass
        self._sync_executor.shutdown(wait=False, cancel_futures=True)
        self.engine.evie_client.close()
        await super().close()

    async def _periodic_sync_loop(self) -> None:
        if self.services is None:
            return
        services = self.services
        await self.wait_until_ready()
        loop = asyncio.get_running_loop()
        while not self.is_closed():
            await asyncio.sleep(SYNC_INTERVAL_SECONDS)
            async with self._sync_lock:
                try:
                    print("[omo-bot] Starting scheduled 12h @omoimei video sync...", flush=True)
                    stats = await loop.run_in_executor(
                        self._sync_executor,
                        lambda: run_sync_cycle(services=services, db_path=self.engine.db_path, blocking_lock=False),
                    )
                    print(f"[omo-bot] 12h sync complete: {stats}", flush=True)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    print(f"[omo-bot] 12h sync error: {type(e).__name__}: {e}", flush=True)
                finally:
                    try:
                        await asyncio.to_thread(self.engine.reload_if_changed)
                    except Exception as e:
                        print(f"[omo-bot] Reload error: {e}", flush=True)


def build_bot(db_path: Path, services: ServiceConfig) -> OmoSearchBot:
    engine = OmoHybridSearchEngine(db_path=db_path, omnievie_url=services.omnievie_url)
    bot = OmoSearchBot(engine=engine, services=services)

    @bot.tree.command(name="omo", description="Search @omoimei videos")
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
                    "Please enter a non-empty search query.",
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

            async def _run_bounded():
                async with bot.search_semaphore:
                    return await asyncio.to_thread(
                        bot.engine.search,
                        trimmed_q,
                        n=MAX_RESULTS_COUNT,
                        allowed_kinds=allowed_kinds,
                        max_per_video=1,
                    )

            hits = await asyncio.wait_for(_run_bounded(), timeout=SEARCH_TIMEOUT_SECONDS)
            print(
                format_query_log_line(str(interaction.user), interaction.user.id, trimmed_q, filter, hits),
                flush=True,
            )
            msg = format_discord_search_reply(trimmed_q, hits, scope=filter)
        except Exception as e:
            search_failed = True
            print(f"[omo-bot] /omo query error ({type(e).__name__}): {e}", flush=True)
            msg = "Search backend is temporarily unavailable. Please try again in a moment."

        try:
            await interaction.followup.send(
                msg,
                allowed_mentions=NO_MENTIONS,
                suppress_embeds=(search_failed or len(hits) == 0),
            )
        except discord.HTTPException as e:
            print(f"[omo-bot] followup.send failed: {e}", flush=True)

    @bot.tree.error
    async def on_app_command_error(interaction: discord.Interaction, error: app_commands.AppCommandError) -> None:
        if isinstance(error, app_commands.CommandOnCooldown):
            try:
                msg = f"Slow down — try again in {error.retry_after:.1f}s."
                if not interaction.response.is_done():
                    await interaction.response.send_message(msg, ephemeral=True, allowed_mentions=NO_MENTIONS)
                else:
                    await interaction.followup.send(msg, ephemeral=True, allowed_mentions=NO_MENTIONS)
            except discord.HTTPException:
                pass
            return
        print(f"[omo-bot] AppCommandError: {type(error).__name__}: {error}", flush=True)

    return bot


def _load_bot_token(token_file: str) -> str:
    if token_file:
        return Path(token_file).read_text(encoding="utf-8").strip()
    return os.environ.get("OMO_DISCORD_TOKEN", "").strip()


def main():
    parser = argparse.ArgumentParser(description="Standalone /omo Discord slash-command bot (OmniEVIE-4B, 12h sync).")
    parser.add_argument(
        "--token-file",
        default="",
        help="Path to file containing Discord bot token (or set OMO_DISCORD_TOKEN env var)",
    )
    parser.add_argument("--db", default=str(DEFAULT_PROD_DB), help="Path to SQLite search DB")
    parser.add_argument("--cli-query", default="", help="Run a one-shot CLI test query and print the exact Discord reply")
    parser.add_argument("--cli-filter", default="all", choices=list(SCOPE_TO_KINDS.keys()))
    add_service_cli_args(parser)
    args = parser.parse_args()

    db_p = Path(args.db)
    if args.cli_query:
        if not (args.omnievie_url or "").strip():
            parser.error("the following service flags are required for --cli-query: --omnievie-url")
        try:
            omnievie_url = normalize_http_endpoint(args.omnievie_url, "--omnievie-url")
        except ValueError as e:
            parser.error(str(e))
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
        raise SystemExit(
            "Error: Discord bot token required. Set OMO_DISCORD_TOKEN env var or pass --token-file /path/to/token."
        )

    bot = build_bot(db_path=db_p, services=services)
    bot.run(token)


if __name__ == "__main__":
    main()
