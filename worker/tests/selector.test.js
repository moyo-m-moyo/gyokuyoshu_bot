import assert from "node:assert/strict";
import test from "node:test";
import { recordPostHistory, selectPoem } from "../src/selector.js";
import { createTestD1 } from "./helpers/d1_sqlite.js";

test("selectPoem prioritizes event poems on event day, deduplicates same-day, and falls back to normal pool", async () => {
  const db = createTestD1({ seed: true });
  try {
    // 2026-02-04 is 立春 (risshun)
    const eventNumbers = new Set();
    let fallbackHit = false;

    for (let hour = 0; hour < 24; hour += 1) {
      const sel = await selectPoem(db, {
        jstDate: "2026-02-04",
        timeSlot: "morning",
        random: () => 0,
      });
      assert.ok(sel);

      if (sel.selectionMode === "event") {
        // Must actually belong to risshun event
        const row = await db
          .prepare(
            "SELECT 1 AS ok FROM poem_events WHERE poem_number = ? AND event_id = 'risshun'"
          )
          .bind(sel.poem.number)
          .first();
        assert.ok(row, `Poem #${sel.poem.number} must have risshun tag`);
        assert.equal(eventNumbers.has(sel.poem.number), false, "no same-day duplicate");
        eventNumbers.add(sel.poem.number);
      } else {
        assert.equal(sel.selectionMode, "event_fallback");
        // Fallback poem must strictly NOT belong to any event
        const ev = await db
          .prepare("SELECT 1 AS bad FROM poem_events WHERE poem_number = ?")
          .bind(sel.poem.number)
          .first();
        assert.equal(ev, null, "fallback poem must not belong to poem_events");
        fallbackHit = true;
        break;
      }

      await recordPostHistory(db, {
        jstDate: "2026-02-04",
        jstHour: hour,
        poemNumber: sel.poem.number,
        replyPoemNumber: sel.replyPoem ? sel.replyPoem.number : null,
        selectionMode: sel.selectionMode,
        postUri: `at://did:plc:test/app.bsky.feed.post/${hour}`,
        replyUri: null,
        createdAt: "2026-02-04T00:00:00Z",
      });
    }

    assert.ok(eventNumbers.size > 0, "must select event poems first");
    assert.equal(fallbackHit, true, "must fall back after exhausting event poems");
  } finally {
    db.close();
  }
});

test("selectPoem on non-event day strictly excludes all event poems, time mismatches, and off-season poems", async () => {
  const db = createTestD1({ seed: true });
  try {
    // 2026-03-10: spring, no events
    const seen = new Set();
    for (let i = 0; i < 20; i += 1) {
      const sel = await selectPoem(db, {
        jstDate: "2026-03-10",
        timeSlot: "night",
        random: () => i / 20,
      });
      assert.ok(sel);
      assert.equal(sel.selectionMode, "normal");
      seen.add(sel.poem.number);

      // Must NOT have any event
      const ev = await db
        .prepare("SELECT event_id FROM poem_events WHERE poem_number = ?")
        .bind(sel.poem.number)
        .first();
      assert.equal(ev, null);

      // Must match spring or any
      const seasonRow = await db
        .prepare(
          "SELECT season FROM poem_seasons WHERE poem_number = ? AND season IN ('spring', 'any')"
        )
        .bind(sel.poem.number)
        .first();
      assert.ok(seasonRow);

      // Must match night or any
      const slotRow = await db
        .prepare(
          "SELECT time_slot FROM poem_time_slots WHERE poem_number = ? AND time_slot IN ('night', 'any')"
        )
        .bind(sel.poem.number)
        .first();
      assert.ok(slotRow);
    }
    assert.ok(seen.size > 10, "uniform selection across different random values");
  } finally {
    db.close();
  }
});

test("selectPoem attaches replyPoem for exchange pairs and notesText for left-note poems", async () => {
  const db = createTestD1({ seed: false });
  try {
    // Minimal synthetic dataset with one exchange pair and one left-note poem
    db.execSql(`
      INSERT INTO calendar_days VALUES ('2026-04-10', 'spring', '[]', 2026, 2, 23, 0, NULL);
      INSERT INTO poems VALUES
        (51, '00051', '巻第一', '春歌上', '按察使公通', '返し', '返歌テキスト', NULL, NULL, 0, 'https://example.test/51'),
        (50, '00050', '巻第一', '春歌上', '前参議経盛', '詞書', '親歌テキスト', NULL, 51, 1, 'https://example.test/50'),
        (2618, '02618', '巻第十九', '釈教歌', '', '', '神仏歌テキスト', 'これは左注なり', NULL, 1, 'https://example.test/2618');
      INSERT INTO poem_seasons VALUES (50, 'spring'), (2618, 'any');
      INSERT INTO poem_time_slots VALUES (50, 'any'), (2618, 'any');
    `);

    const selPair = await selectPoem(db, {
      jstDate: "2026-04-10",
      timeSlot: "day",
      random: () => 0.0, // picks #50
    });
    assert.equal(selPair.poem.number, 50);
    assert.equal(selPair.replyPoem.number, 51);
    assert.equal(selPair.notesText, null);

    const selNote = await selectPoem(db, {
      jstDate: "2026-04-10",
      timeSlot: "day",
      random: () => 0.99, // picks #2618
    });
    assert.equal(selNote.poem.number, 2618);
    assert.equal(selNote.replyPoem, null);
    assert.equal(selNote.notesText, "これは左注なり");
  } finally {
    db.close();
  }
});

test("selectPoem throws on missing calendar date and returns null when all candidates are posted", async () => {
  const db = createTestD1({ seed: false });
  try {
    await assert.rejects(
      () => selectPoem(db, { jstDate: "2099-01-01", timeSlot: "day" }),
      /No calendar_days entry/
    );

    db.execSql(`
      INSERT INTO calendar_days VALUES ('2026-04-10', 'spring', '[]', 2026, 2, 23, 0, NULL);
      INSERT INTO poems VALUES (10, '00010', '巻第一', '春歌上', '作者', '', '和歌', NULL, NULL, 1, 'https://example.test/10');
      INSERT INTO poem_seasons VALUES (10, 'spring');
      INSERT INTO poem_time_slots VALUES (10, 'day');
    `);

    const first = await selectPoem(db, { jstDate: "2026-04-10", timeSlot: "day" });
    assert.equal(first.poem.number, 10);

    await recordPostHistory(db, {
      jstDate: "2026-04-10",
      jstHour: 12,
      poemNumber: 10,
      replyPoemNumber: null,
      selectionMode: "normal",
      postUri: "at://did:plc:test/app.bsky.feed.post/1",
      replyUri: null,
      createdAt: "2026-04-10T03:00:00Z",
    });

    const exhausted = await selectPoem(db, { jstDate: "2026-04-10", timeSlot: "day" });
    assert.equal(exhausted, null);
  } finally {
    db.close();
  }
});
