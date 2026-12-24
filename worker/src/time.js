/**
 * JST date/hour conversion and Spec #2 time-slot mapping.
 *
 * Time slots (JST):
 *   dawn    : 04:00 - 06:59
 *   morning : 07:00 - 10:59
 *   day     : 11:00 - 15:59
 *   evening : 16:00 - 18:59
 *   night   : 19:00 - 03:59
 */

const JST_OFFSET_MS = 9 * 60 * 60 * 1000;

/**
 * Map JST hour (0..23) to Spec #2 time slot.
 * @param {number} jstHour
 * @returns {"dawn" | "morning" | "day" | "evening" | "night"}
 */
export function getTimeSlot(jstHour) {
  if (!Number.isInteger(jstHour) || jstHour < 0 || jstHour > 23) {
    throw new RangeError(`Invalid JST hour: ${jstHour}`);
  }
  if (jstHour >= 4 && jstHour <= 6) {
    return "dawn";
  }
  if (jstHour >= 7 && jstHour <= 10) {
    return "morning";
  }
  if (jstHour >= 11 && jstHour <= 15) {
    return "day";
  }
  if (jstHour >= 16 && jstHour <= 18) {
    return "evening";
  }
  return "night";
}

/**
 * Convert a Date (or epoch ms) into JST YYYY-MM-DD, hour (0..23), and time slot.
 * @param {Date | number} [input]
 * @returns {{ jstDate: string, jstHour: number, timeSlot: "dawn" | "morning" | "day" | "evening" | "night" }}
 */
export function getJstDateTime(input = new Date()) {
  const date = input instanceof Date ? input : new Date(input);
  const utcMs = date.getTime();
  if (Number.isNaN(utcMs)) {
    throw new RangeError(`Invalid date input: ${input}`);
  }

  // Shift epoch by +9h and read UTC components so calculation is independent of host TZ
  const jst = new Date(utcMs + JST_OFFSET_MS);
  const year = String(jst.getUTCFullYear()).padStart(4, "0");
  const month = String(jst.getUTCMonth() + 1).padStart(2, "0");
  const day = String(jst.getUTCDate()).padStart(2, "0");
  const jstHour = jst.getUTCHours();

  return {
    jstDate: `${year}-${month}-${day}`,
    jstHour,
    timeSlot: getTimeSlot(jstHour),
  };
}
