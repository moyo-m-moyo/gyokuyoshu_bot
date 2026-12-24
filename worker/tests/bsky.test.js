import assert from "node:assert/strict";
import test from "node:test";
import {
  decodeJwtExp,
  getValidSession,
  isTokenExpiringSoon,
  postThread,
} from "../src/bsky.js";
import worker, { runScheduledPost } from "../src/index.js";
import { createTestD1 } from "./helpers/d1_sqlite.js";

/**
 * Create a synthetic unsigned JWT with a specific numeric `exp` claim (epoch seconds).
 * @param {number} expSeconds
 */
function makeJwt(expSeconds) {
  const encode = (obj) =>
    Buffer.from(JSON.stringify(obj), "utf8").toString("base64url");
  return `${encode({ alg: "HS256", typ: "JWT" })}.${encode({ exp: expSeconds })}.sig`;
}

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "content-type": "application/json" },
  });
}

test("decodeJwtExp and isTokenExpiringSoon evaluate token freshness accurately", () => {
  const nowMs = Date.parse("2026-05-01T00:00:00Z");
  const nowSec = Math.floor(nowMs / 1000);

  const freshJwt = makeJwt(nowSec + 3600);
  const soonJwt = makeJwt(nowSec + 120);
  const expiredJwt = makeJwt(nowSec - 10);

  assert.equal(decodeJwtExp(freshJwt), nowSec + 3600);
  assert.equal(decodeJwtExp("not-a-jwt"), null);
  assert.equal(isTokenExpiringSoon(freshJwt, nowMs), false);
  assert.equal(isTokenExpiringSoon(soonJwt, nowMs), true);
  assert.equal(isTokenExpiringSoon(expiredJwt, nowMs), true);
  assert.equal(isTokenExpiringSoon("bad", nowMs), true);
});

test("getValidSession reuses cached fresh JWT without calling Bluesky API", async () => {
  const db = createTestD1({ seed: false });
  try {
    const now = new Date("2026-05-01T00:00:00Z");
    const freshJwt = makeJwt(Math.floor(now.getTime() / 1000) + 7200);
    await db
      .prepare(
        "INSERT INTO bsky_session (id, did, handle, access_jwt, refresh_jwt, updated_at) VALUES (1, ?, ?, ?, ?, ?)"
      )
      .bind("did:plc:cached", "gyokuyoshu.bsky.social", freshJwt, "ref-1", now.toISOString())
      .run();

    let fetchCalls = 0;
    const session = await getValidSession(
      db,
      { BSKY_HANDLE: "gyokuyoshu.bsky.social", BSKY_APP_PASSWORD: "secret" },
      {
        now: () => now,
        fetchImpl: async () => {
          fetchCalls += 1;
          throw new Error("Should not call network when cached token is fresh");
        },
      }
    );

    assert.equal(fetchCalls, 0);
    assert.equal(session.did, "did:plc:cached");
    assert.equal(session.accessJwt, freshJwt);
  } finally {
    db.close();
  }
});

test("getValidSession refreshes expiring JWT via refreshSession and persists update", async () => {
  const db = createTestD1({ seed: false });
  try {
    const now = new Date("2026-05-01T00:00:00Z");
    const expiringJwt = makeJwt(Math.floor(now.getTime() / 1000) + 60);
    const refreshedJwt = makeJwt(Math.floor(now.getTime() / 1000) + 7200);
    await db
      .prepare(
        "INSERT INTO bsky_session (id, did, handle, access_jwt, refresh_jwt, updated_at) VALUES (1, ?, ?, ?, ?, ?)"
      )
      .bind("did:plc:cached", "gyokuyoshu.bsky.social", expiringJwt, "ref-old", now.toISOString())
      .run();

    const calls = [];
    const session = await getValidSession(
      db,
      { BSKY_HANDLE: "gyokuyoshu.bsky.social", BSKY_APP_PASSWORD: "secret" },
      {
        now: () => now,
        fetchImpl: async (url, init) => {
          calls.push({ url, init });
          return jsonResponse({
            did: "did:plc:cached",
            handle: "gyokuyoshu.bsky.social",
            accessJwt: refreshedJwt,
            refreshJwt: "ref-new",
          });
        },
      }
    );

    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, "https://bsky.social/xrpc/com.atproto.server.refreshSession");
    assert.equal(calls[0].init.headers.Authorization, "Bearer ref-old");
    assert.equal(session.accessJwt, refreshedJwt);

    const stored = await db.prepare("SELECT access_jwt, refresh_jwt FROM bsky_session WHERE id = 1").first();
    assert.equal(stored.access_jwt, refreshedJwt);
    assert.equal(stored.refresh_jwt, "ref-new");
  } finally {
    db.close();
  }
});

test("getValidSession falls back to createSession when refreshSession fails", async () => {
  const db = createTestD1({ seed: false });
  try {
    const now = new Date("2026-05-01T00:00:00Z");
    const expiredJwt = makeJwt(Math.floor(now.getTime() / 1000) - 100);
    const createdJwt = makeJwt(Math.floor(now.getTime() / 1000) + 7200);
    await db
      .prepare(
        "INSERT INTO bsky_session (id, did, handle, access_jwt, refresh_jwt, updated_at) VALUES (1, ?, ?, ?, ?, ?)"
      )
      .bind("did:plc:old", "gyokuyoshu.bsky.social", expiredJwt, "ref-expired", now.toISOString())
      .run();

    const urls = [];
    const session = await getValidSession(
      db,
      { BSKY_HANDLE: "gyokuyoshu.bsky.social", BSKY_APP_PASSWORD: "app-pw" },
      {
        now: () => now,
        fetchImpl: async (url, init) => {
          urls.push(url);
          if (url.endsWith("com.atproto.server.refreshSession")) {
            return jsonResponse({ error: "ExpiredToken" }, 400);
          }
          const body = JSON.parse(init.body);
          assert.equal(body.identifier, "gyokuyoshu.bsky.social");
          assert.equal(body.password, "app-pw");
          return jsonResponse({
            did: "did:plc:new",
            handle: "gyokuyoshu.bsky.social",
            accessJwt: createdJwt,
            refreshJwt: "ref-fresh",
          });
        },
      }
    );

    assert.deepEqual(urls, [
      "https://bsky.social/xrpc/com.atproto.server.refreshSession",
      "https://bsky.social/xrpc/com.atproto.server.createSession",
    ]);
    assert.equal(session.did, "did:plc:new");
    assert.equal(session.accessJwt, createdJwt);
  } finally {
    db.close();
  }
});

test("postThread creates root + reply records with langs=['ja'] and proper root/parent refs", async () => {
  const db = createTestD1({ seed: false });
  try {
    const now = new Date("2026-05-01T00:00:00Z");
    const freshJwt = makeJwt(Math.floor(now.getTime() / 1000) + 7200);
    await db
      .prepare(
        "INSERT INTO bsky_session (id, did, handle, access_jwt, refresh_jwt, updated_at) VALUES (1, ?, ?, ?, ?, ?)"
      )
      .bind("did:plc:bot", "gyokuyoshu.bsky.social", freshJwt, "ref-1", now.toISOString())
      .run();

    const payloads = [];
    let seq = 0;
    const result = await postThread(db, { DRY_RUN: "false" }, ["親ポスト", "返信ポスト"], {
      now: () => now,
      fetchImpl: async (url, init) => {
        assert.equal(url, "https://bsky.social/xrpc/com.atproto.repo.createRecord");
        assert.equal(init.headers.Authorization, `Bearer ${freshJwt}`);
        const body = JSON.parse(init.body);
        payloads.push(body);
        seq += 1;
        return jsonResponse({
          uri: `at://did:plc:bot/app.bsky.feed.post/post${seq}`,
          cid: `bafycid${seq}`,
        });
      },
    });

    assert.equal(result.dryRun, false);
    assert.equal(result.postUri, "at://did:plc:bot/app.bsky.feed.post/post1");
    assert.equal(result.replyUri, "at://did:plc:bot/app.bsky.feed.post/post2");
    assert.equal(payloads.length, 2);

    assert.deepEqual(payloads[0].record.langs, ["ja"]);
    assert.equal(payloads[0].record.text, "親ポスト");
    assert.equal(payloads[0].record.reply, undefined);

    assert.deepEqual(payloads[1].record.langs, ["ja"]);
    assert.equal(payloads[1].record.text, "返信ポスト");
    assert.deepEqual(payloads[1].record.reply, {
      root: { uri: "at://did:plc:bot/app.bsky.feed.post/post1", cid: "bafycid1" },
      parent: { uri: "at://did:plc:bot/app.bsky.feed.post/post1", cid: "bafycid1" },
    });
  } finally {
    db.close();
  }
});

test("postThread in DRY_RUN mode makes zero HTTP calls and logs posts", async () => {
  const db = createTestD1({ seed: false });
  try {
    const logs = [];
    const res = await postThread(db, { DRY_RUN: "true" }, ["テスト和歌"], {
      fetchImpl: async () => {
        throw new Error("DRY_RUN must never call fetch");
      },
      logger: { log: (m) => logs.push(m), warn: () => {} },
    });
    assert.equal(res.dryRun, true);
    assert.equal(res.postUri, null);
    assert.equal(logs.length, 1);
    assert.match(logs[0], /\[DRY_RUN\]/);
  } finally {
    db.close();
  }
});

test("runScheduledPost executes end-to-end selection, thread posting, and post_history recording", async () => {
  const db = createTestD1({ seed: true });
  try {
    const now = new Date("2026-02-04T00:00:00Z"); // 2026-02-04 09:00 JST (立春, morning)
    const createdJwt = makeJwt(Math.floor(now.getTime() / 1000) + 7200);
    const endpoints = [];

    const summary = await runScheduledPost(
      {
        DB: db,
        DRY_RUN: "false",
        BSKY_HANDLE: "gyokuyoshu.bsky.social",
        BSKY_APP_PASSWORD: "secret",
      },
      {
        scheduledTime: now.getTime(),
        now: () => now,
        random: () => 0,
        fetchImpl: async (url) => {
          endpoints.push(url);
          if (url.endsWith("com.atproto.server.createSession")) {
            return jsonResponse({
              did: "did:plc:e2e",
              handle: "gyokuyoshu.bsky.social",
              accessJwt: createdJwt,
              refreshJwt: "ref-e2e",
            });
          }
          return jsonResponse({
            uri: "at://did:plc:e2e/app.bsky.feed.post/r1",
            cid: "bafye2e1",
          });
        },
      }
    );

    assert.equal(summary.skipped, false);
    assert.equal(summary.dryRun, false);
    assert.equal(summary.jstDate, "2026-02-04");
    assert.equal(summary.jstHour, 9);
    assert.equal(summary.timeSlot, "morning");
    assert.equal(summary.selectionMode, "event");
    assert.equal(summary.poemNumber, 1);
    assert.equal(summary.postUri, "at://did:plc:e2e/app.bsky.feed.post/r1");
    assert.deepEqual(endpoints, [
      "https://bsky.social/xrpc/com.atproto.server.createSession",
      "https://bsky.social/xrpc/com.atproto.repo.createRecord",
    ]);

    const historyRow = await db
      .prepare("SELECT * FROM post_history WHERE jst_date = '2026-02-04'")
      .first();
    assert.equal(historyRow.poem_number, 1);
    assert.equal(historyRow.jst_hour, 9);
    assert.equal(historyRow.selection_mode, "event");
    assert.equal(historyRow.post_uri, "at://did:plc:e2e/app.bsky.feed.post/r1");
  } finally {
    db.close();
  }
});

test("worker.fetch returns 200 OK healthcheck without triggering any post", async () => {
  const res = await worker.fetch(new Request("https://gyokuyoshu-bot.workers.dev/"));
  assert.equal(res.status, 200);
  assert.equal(await res.text(), "gyokuyoshu-bot ok\n");
});
