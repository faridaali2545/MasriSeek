// The public copy of the site has no recordings or transcripts (Casablanca is CC BY-NC-ND). Its "How it works"
// story runs on this instead: a phrase the team wrote, guesses in the style Whisper writes, a drawn waveform and
// made-up scores. Every page that shows it says it is an illustration.

function drawnPeaks(n = 600, dur = 3.4) {
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  return Array.from({ length: n }, (_, i) => {
    const t = (i / n) * dur;
    const speech = (t > 0.35 && t < 1.55) || (t > 1.7 && t < 2.95) ? 1 : 0.08;   // two words with a short pause
    const syll = 0.55 + 0.45 * Math.abs(Math.sin(t * 9.5));
    return speech * syll * (0.6 + 0.4 * rnd());
  });
}

export const ILLUSTRATION = {
  q: "الثلاجة فاضية",
  wave: { duration: 3.4, peaks: drawnPeaks() },
  clip: { span_s: [0.35, 2.95], start_s: 0.35, prob: 0.86, check: true, html: "<mark>التلاجه فاضيه</mark> خالص" },
  trace: {
    n_hyps: 5, hyp_rank: 1, edits: ["ث→ت"], delta: 1.4,
    hyps: [
      { html: "<mark>التلاجه فاضيه</mark> خالص", exact: false },
      { html: "التلاجة فاضية خالص", exact: false },
      { html: "التلاجه فاضي خالص", exact: false },
      { html: "والتلاجه فاضيه خالص", exact: false },
      { html: "التلاجه فاضيه خالص يا", exact: false },
    ],
  },
  kw: { first_correct: null },
  ms: { first_correct: 1 },
};
