/**
 * Poem selection engine adhering strictly to Spec #2, #3, and #4:
 * 1. Fetch active_season and active_events for jstDate from calendar_days.
 * 2. Exclude all poems already posted on jstDate in post_history.
 * 3. On event days, prioritize unposted event poems matching (timeSlot OR 'any'),
 *    uniformly at random (ignoring season mismatch due to lunar/Gregorian offset).
 * 4. On non-event days, or if event poems are exhausted, draw uniformly at random
 *    from non-event poems (strictly excluding every poem in poem_events) matching
 *    (active_season OR 'any') AND (timeSlot OR 'any').
 * 5. Attach replyPoem if reply_number is set.
 */

const POEM_SELECT_COLUMNS = `
  p.number,
  p.number_raw,
  p.volume,
  p.category,
  p.author,
  p.kotobagaki,
  p.waka_display,
  p.notes_text,
  p.reply_number,
  p.source_url
`;

/**
 * Pick one item uniformly at random from a non-empty array.
 * @template T
 * @param {T[]} items
 * @param {() => number} random
 * @returns {T}
 */
function pickUniform(items, random) {
  const r = random();
  const idx = Math.min(items.length - 1, Math.max(0, Math.floor(r * items.length)));
  return items[idx];
}

/**
 * Load calendar metadata for a given JST date.
 * @param {any} db D1Database
 * @param {string} jstDate YYYY-MM-DD
 */
export async function getCalendarDay(db, jstDate) {
  const row = await db
    .prepare(
      `SELECT jst_date, active_season, active_events_json,
              lunar_year, lunar_month, lunar_day, is_leap_month, solar_term
       FROM calendar_days
       WHERE jst_date = ?`
    )
    .bind(jstDate)
    .first();

  if (!row) {
    throw new Error(`No calendar_days entry found for JST date ${jstDate}`);
  }

  const activeEvents = JSON.parse(row.active_events_json);
  if (!Array.isArray(activeEvents)) {
    throw new Error(`Invalid active_events_json for ${jstDate}`);
  }

  return {
    jstDate: row.jst_date,
    activeSeason: row.active_season,
    activeEvents,
    lunarYear: row.lunar_year,
    lunarMonth: row.lunar_month,
    lunarDay: row.lunar_day,
    isLeapMonth: Boolean(row.is_leap_month),
    solarTerm: row.solar_term ?? null,
  };
}

/**
 * Query unposted event poem candidates for activeEvents and timeSlot.
 * @param {any} db D1Database
 * @param {string[]} activeEvents
 * @param {string} timeSlot
 * @param {string} jstDate
 */
async function queryEventCandidates(db, activeEvents, timeSlot, jstDate) {
  const placeholders = activeEvents.map(() => "?").join(", ");
  const sql = `
    SELECT ${POEM_SELECT_COLUMNS}
    FROM poems p
    WHERE p.is_selectable = 1
      AND EXISTS (
        SELECT 1 FROM poem_events pe
        WHERE pe.poem_number = p.number
          AND pe.event_id IN (${placeholders})
      )
      AND EXISTS (
        SELECT 1 FROM poem_time_slots pts
        WHERE pts.poem_number = p.number
          AND pts.time_slot IN (?, 'any')
      )
      AND NOT EXISTS (
        SELECT 1 FROM post_history ph
        WHERE ph.jst_date = ?
          AND ph.poem_number = p.number
      )
    ORDER BY p.number ASC
  `;
  const result = await db
    .prepare(sql)
    .bind(...activeEvents, timeSlot, jstDate)
    .all();
  return result.results ?? [];
}

/**
 * Query unposted normal-pool candidates (strictly excluding all event poems).
 * @param {any} db D1Database
 * @param {string} activeSeason
 * @param {string} timeSlot
 * @param {string} jstDate
 */
async function queryNormalCandidates(db, activeSeason, timeSlot, jstDate) {
  const sql = `
    SELECT ${POEM_SELECT_COLUMNS}
    FROM poems p
    WHERE p.is_selectable = 1
      AND NOT EXISTS (
        SELECT 1 FROM poem_events pe
        WHERE pe.poem_number = p.number
      )
      AND EXISTS (
        SELECT 1 FROM poem_seasons ps
        WHERE ps.poem_number = p.number
          AND ps.season IN (?, 'any')
      )
      AND EXISTS (
        SELECT 1 FROM poem_time_slots pts
        WHERE pts.poem_number = p.number
          AND pts.time_slot IN (?, 'any')
      )
      AND NOT EXISTS (
        SELECT 1 FROM post_history ph
        WHERE ph.jst_date = ?
          AND ph.poem_number = p.number
      )
    ORDER BY p.number ASC
  `;
  const result = await db
    .prepare(sql)
    .bind(activeSeason, timeSlot, jstDate)
    .all();
  return result.results ?? [];
}

/**
 * Select a poem (and its optional reply poem or left note) for the given JST date & time slot.
 * @param {any} db D1Database
 * @param {{ jstDate: string, timeSlot: string, random?: () => number }} params
 */
export async function selectPoem(db, { jstDate, timeSlot, random = Math.random }) {
  const calendarDay = await getCalendarDay(db, jstDate);

  let chosen = null;
  let selectionMode = "normal";

  if (calendarDay.activeEvents.length > 0) {
    const eventCandidates = await queryEventCandidates(
      db,
      calendarDay.activeEvents,
      timeSlot,
      jstDate
    );
    if (eventCandidates.length > 0) {
      chosen = pickUniform(eventCandidates, random);
      selectionMode = "event";
    } else {
      selectionMode = "event_fallback";
    }
  }

  if (!chosen) {
    const normalCandidates = await queryNormalCandidates(
      db,
      calendarDay.activeSeason,
      timeSlot,
      jstDate
    );
    if (normalCandidates.length === 0) {
      return null;
    }
    chosen = pickUniform(normalCandidates, random);
  }

  let replyPoem = null;
  if (chosen.reply_number !== null && chosen.reply_number !== undefined) {
    replyPoem = await db
      .prepare(`SELECT ${POEM_SELECT_COLUMNS} FROM poems p WHERE p.number = ?`)
      .bind(chosen.reply_number)
      .first();
    if (!replyPoem) {
      throw new Error(
        `Reply poem #${chosen.reply_number} referenced by #${chosen.number} not found`
      );
    }
  }

  return {
    poem: chosen,
    replyPoem,
    notesText: chosen.notes_text ?? null,
    selectionMode,
    calendarDay,
  };
}

/**
 * Record a completed post into post_history.
 * @param {any} db D1Database
 * @param {{
 *   jstDate: string,
 *   jstHour: number,
 *   poemNumber: number,
 *   replyPoemNumber: number | null,
 *   selectionMode: string,
 *   postUri: string | null,
 *   replyUri: string | null,
 *   createdAt: string,
 * }} entry
 */
export async function recordPostHistory(db, entry) {
  await db
    .prepare(
      `INSERT INTO post_history (
        jst_date, jst_hour, poem_number, reply_poem_number,
        selection_mode, post_uri, reply_uri, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
    )
    .bind(
      entry.jstDate,
      entry.jstHour,
      entry.poemNumber,
      entry.replyPoemNumber ?? null,
      entry.selectionMode,
      entry.postUri ?? null,
      entry.replyUri ?? null,
      entry.createdAt
    )
    .run();
}
