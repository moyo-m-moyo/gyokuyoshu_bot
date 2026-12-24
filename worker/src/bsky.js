/**
 * Minimal AT Protocol (Bluesky) client using standard fetch and D1 session cache.
 *
 * - Reuses cached JWT from bsky_session (id = 1) to stay far below the 300/day createSession limit.
 * - Refreshes via com.atproto.server.refreshSession when access_jwt is near expiration.
 * - Falls back to com.atproto.server.createSession only when cache is missing or refresh fails.
 * - Posts single or threaded app.bsky.feed.post records with langs: ["ja"].
 * - Respects DRY_RUN === "true" (logs only, makes zero network calls).
 */

export const DEFAULT_BSKY_SERVICE = "https://bsky.social";
export const REFRESH_BUFFER_SECONDS = 300;

/**
 * Decode a base64url-encoded string into UTF-8 text.
 * Works in both Cloudflare Workers and Node.js.
 * @param {string} segment
 * @returns {string}
 */
function decodeBase64Url(segment) {
  const padded = segment.replace(/-/g, "+").replace(/_/g, "/") +
    "=".repeat((4 - (segment.length % 4)) % 4);
  const binary = atob(padded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new TextDecoder().decode(bytes);
}

/**
 * Extract numeric `exp` claim (Unix epoch seconds) from a JWT, or null if malformed.
 * @param {string} jwt
 * @returns {number | null}
 */
export function decodeJwtExp(jwt) {
  if (typeof jwt !== "string") {
    return null;
  }
  const parts = jwt.split(".");
  if (parts.length !== 3) {
    return null;
  }
  try {
    const payload = JSON.parse(decodeBase64Url(parts[1]));
    return typeof payload.exp === "number" ? payload.exp : null;
  } catch {
    return null;
  }
}

/**
 * Return true if JWT is missing, unparseable, expired, or expires within bufferSeconds.
 * @param {string} jwt
 * @param {number} nowMs
 * @param {number} [bufferSeconds]
 * @returns {boolean}
 */
export function isTokenExpiringSoon(
  jwt,
  nowMs,
  bufferSeconds = REFRESH_BUFFER_SECONDS
) {
  const exp = decodeJwtExp(jwt);
  if (exp === null) {
    return true;
  }
  const nowSec = nowMs / 1000;
  return exp <= nowSec + bufferSeconds;
}

/**
 * Persist Bluesky session in the single-row bsky_session table (id = 1).
 * @param {any} db
 * @param {{ did: string, handle: string, accessJwt: string, refreshJwt: string }} session
 * @param {string} updatedAt
 */
async function saveSession(db, session, updatedAt) {
  await db
    .prepare(
      `INSERT OR REPLACE INTO bsky_session (
        id, did, handle, access_jwt, refresh_jwt, updated_at
      ) VALUES (1, ?, ?, ?, ?, ?)`
    )
    .bind(
      session.did,
      session.handle,
      session.accessJwt,
      session.refreshJwt,
      updatedAt
    )
    .run();
}

/**
 * Load cached session from bsky_session (id = 1).
 * @param {any} db
 */
async function loadCachedSession(db) {
  const row = await db
    .prepare(
      `SELECT did, handle, access_jwt, refresh_jwt, updated_at
       FROM bsky_session
       WHERE id = 1`
    )
    .first();
  if (!row) {
    return null;
  }
  return {
    did: row.did,
    handle: row.handle,
    accessJwt: row.access_jwt,
    refreshJwt: row.refresh_jwt,
    updatedAt: row.updated_at,
  };
}

/**
 * Call com.atproto.server.refreshSession.
 * @param {string} service
 * @param {string} refreshJwt
 * @param {typeof fetch} fetchImpl
 */
async function callRefreshSession(service, refreshJwt, fetchImpl) {
  const res = await fetchImpl(
    `${service}/xrpc/com.atproto.server.refreshSession`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${refreshJwt}`,
      },
    }
  );
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`refreshSession failed (${res.status}): ${body}`);
  }
  const data = await res.json();
  if (!data?.did || !data?.accessJwt || !data?.refreshJwt) {
    throw new Error("refreshSession returned incomplete session payload");
  }
  return data;
}

/**
 * Call com.atproto.server.createSession.
 * @param {string} service
 * @param {string} handle
 * @param {string} appPassword
 * @param {typeof fetch} fetchImpl
 */
async function callCreateSession(service, handle, appPassword, fetchImpl) {
  if (!handle || !appPassword) {
    throw new Error("Missing BSKY_HANDLE or BSKY_APP_PASSWORD secret");
  }
  const res = await fetchImpl(
    `${service}/xrpc/com.atproto.server.createSession`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        identifier: handle,
        password: appPassword,
      }),
    }
  );
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`createSession failed (${res.status}): ${body}`);
  }
  const data = await res.json();
  if (!data?.did || !data?.accessJwt || !data?.refreshJwt) {
    throw new Error("createSession returned incomplete session payload");
  }
  return data;
}

/**
 * Obtain a valid Bluesky session using cache -> refreshSession -> createSession.
 * @param {any} db
 * @param {Record<string, any>} env
 * @param {{ fetchImpl?: typeof fetch, now?: () => Date, bufferSeconds?: number, forceRefresh?: boolean }} [options]
 */
export async function getValidSession(db, env, options = {}) {
  const {
    fetchImpl = fetch,
    now = () => new Date(),
    bufferSeconds = REFRESH_BUFFER_SECONDS,
    forceRefresh = false,
  } = options;
  const service = (env.BSKY_SERVICE || DEFAULT_BSKY_SERVICE).replace(/\/+$/, "");
  const nowDate = now();
  const nowIso = nowDate.toISOString();

  const cached = await loadCachedSession(db);
  if (
    cached &&
    !forceRefresh &&
    !isTokenExpiringSoon(cached.accessJwt, nowDate.getTime(), bufferSeconds)
  ) {
    return cached;
  }

  if (cached && cached.refreshJwt) {
    try {
      const refreshed = await callRefreshSession(
        service,
        cached.refreshJwt,
        fetchImpl
      );
      const nextSession = {
        did: refreshed.did,
        handle: refreshed.handle,
        accessJwt: refreshed.accessJwt,
        refreshJwt: refreshed.refreshJwt,
      };
      await saveSession(db, nextSession, nowIso);
      return nextSession;
    } catch {
      // Refresh token expired/revoked -> fall back to createSession
    }
  }

  const created = await callCreateSession(
    service,
    env.BSKY_HANDLE,
    env.BSKY_APP_PASSWORD,
    fetchImpl
  );
  const nextSession = {
    did: created.did,
    handle: created.handle,
    accessJwt: created.accessJwt,
    refreshJwt: created.refreshJwt,
  };
  await saveSession(db, nextSession, nowIso);
  return nextSession;
}

/**
 * Create a single app.bsky.feed.post record via com.atproto.repo.createRecord.
 * @param {{ did: string, accessJwt: string }} session
 * @param {{ text: string, reply?: { root: { uri: string, cid: string }, parent: { uri: string, cid: string } } | null, createdAt: string }} payload
 * @param {{ service?: string, fetchImpl?: typeof fetch }} [options]
 * @returns {Promise<{ uri: string, cid: string }>}
 */
export async function createPostRecord(session, payload, options = {}) {
  const service = (options.service || DEFAULT_BSKY_SERVICE).replace(/\/+$/, "");
  const fetchImpl = options.fetchImpl || fetch;

  const record = {
    $type: "app.bsky.feed.post",
    text: payload.text,
    langs: ["ja"],
    createdAt: payload.createdAt,
  };
  if (payload.reply) {
    record.reply = payload.reply;
  }

  const res = await fetchImpl(
    `${service}/xrpc/com.atproto.repo.createRecord`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${session.accessJwt}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        repo: session.did,
        collection: "app.bsky.feed.post",
        record,
      }),
    }
  );
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`createRecord failed (${res.status}): ${body}`);
  }
  const data = await res.json();
  return { uri: data.uri, cid: data.cid };
}

/**
 * Post one or more texts as a Bluesky thread (root + sequential replies).
 * When env.DRY_RUN === "true", logs posts and makes zero Bluesky API calls.
 *
 * @param {any} db
 * @param {Record<string, any>} env
 * @param {string[]} posts
 * @param {{ fetchImpl?: typeof fetch, now?: () => Date, logger?: Console }} [options]
 */
export async function postThread(db, env, posts, options = {}) {
  if (!Array.isArray(posts) || posts.length === 0) {
    throw new Error("posts must be a non-empty array");
  }
  const { fetchImpl = fetch, now = () => new Date(), logger = console } = options;
  const isDryRun = String(env.DRY_RUN ?? "false").toLowerCase() === "true";

  if (isDryRun) {
    for (let i = 0; i < posts.length; i += 1) {
      logger.log(`[DRY_RUN] post[${i}]:\n${posts[i]}`);
    }
    return {
      dryRun: true,
      postUri: null,
      replyUri: null,
      results: [],
    };
  }

  const service = (env.BSKY_SERVICE || DEFAULT_BSKY_SERVICE).replace(/\/+$/, "");
  const session = await getValidSession(db, env, { fetchImpl, now });

  /** @type {Array<{ uri: string, cid: string }>} */
  const results = [];
  let rootRef = null;
  let parentRef = null;

  for (let i = 0; i < posts.length; i += 1) {
    const createdAt = now().toISOString();
    const reply =
      rootRef && parentRef
        ? {
            root: { uri: rootRef.uri, cid: rootRef.cid },
            parent: { uri: parentRef.uri, cid: parentRef.cid },
          }
        : null;
    const created = await createPostRecord(
      session,
      { text: posts[i], reply, createdAt },
      { service, fetchImpl }
    );
    results.push(created);
    if (!rootRef) {
      rootRef = created;
    }
    parentRef = created;
  }

  return {
    dryRun: false,
    postUri: results[0]?.uri ?? null,
    replyUri: results[1]?.uri ?? null,
    results,
  };
}
