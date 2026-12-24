/**
 * Cloudflare Workers entrypoint for Gyokuyoshu Bluesky Bot.
 *
 * - scheduled(): runs hourly via Cron Trigger ("0 * * * *"), selecting a poem
 *   for the current JST date & time slot, formatting, posting to Bluesky, and
 *   recording to post_history.
 * - fetch(): minimal healthcheck only (never triggers posting without auth).
 */

import { postThread } from "./bsky.js";
import { formatThreadPosts } from "./formatter.js";
import { recordPostHistory, selectPoem } from "./selector.js";
import { getJstDateTime } from "./time.js";

/**
 * Execute one scheduled posting cycle.
 * @param {Record<string, any>} env
 * @param {{
 *   scheduledTime?: number | Date,
 *   fetchImpl?: typeof fetch,
 *   random?: () => number,
 *   now?: () => Date,
 *   logger?: Console,
 * }} [options]
 */
export async function runScheduledPost(env, options = {}) {
  const {
    scheduledTime = Date.now(),
    fetchImpl = fetch,
    random = Math.random,
    now = () => new Date(),
    logger = console,
  } = options;

  const { jstDate, jstHour, timeSlot } = getJstDateTime(scheduledTime);
  const selection = await selectPoem(env.DB, { jstDate, timeSlot, random });
  if (!selection) {
    logger.warn(
      `No eligible poem candidates for ${jstDate} ${String(jstHour).padStart(2, "0")}:00 JST (${timeSlot})`
    );
    return {
      skipped: true,
      reason: "no_candidates",
      jstDate,
      jstHour,
      timeSlot,
    };
  }

  const formatted = formatThreadPosts(selection);
  const postResult = await postThread(env.DB, env, formatted.posts, {
    fetchImpl,
    now,
    logger,
  });

  if (!postResult.dryRun) {
    await recordPostHistory(env.DB, {
      jstDate,
      jstHour,
      poemNumber: selection.poem.number,
      replyPoemNumber: selection.replyPoem ? selection.replyPoem.number : null,
      selectionMode: selection.selectionMode,
      postUri: postResult.postUri,
      replyUri: postResult.replyUri,
      createdAt: now().toISOString(),
    });
  }

  return {
    skipped: false,
    dryRun: postResult.dryRun,
    jstDate,
    jstHour,
    timeSlot,
    selectionMode: selection.selectionMode,
    poemNumber: selection.poem.number,
    replyPoemNumber: selection.replyPoem ? selection.replyPoem.number : null,
    postCount: formatted.posts.length,
    postUri: postResult.postUri,
    replyUri: postResult.replyUri,
  };
}

export default {
  /**
   * Minimal healthcheck endpoint. Posting is strictly restricted to Cron Triggers.
   */
  async fetch() {
    return new Response("gyokuyoshu-bot ok\n", {
      status: 200,
      headers: {
        "content-type": "text/plain; charset=utf-8",
        "cache-control": "no-store",
      },
    });
  },

  /**
   * Hourly Cron Trigger handler.
   * @param {{ scheduledTime?: number }} event
   * @param {Record<string, any>} env
   * @param {{ waitUntil?: (p: Promise<any>) => void }} ctx
   */
  async scheduled(event, env, ctx) {
    const task = runScheduledPost(env, {
      scheduledTime: event?.scheduledTime ?? Date.now(),
    });
    if (ctx && typeof ctx.waitUntil === "function") {
      ctx.waitUntil(task);
    }
    await task;
  },
};
