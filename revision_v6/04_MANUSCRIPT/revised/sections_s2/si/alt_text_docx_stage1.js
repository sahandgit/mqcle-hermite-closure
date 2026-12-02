// Alt text for the figures and tables of the revised main text (editorial requirement ED-3).
// Numbers are read from paper_values.tex / paper_values_rev.json, the same sources as the manuscript.
// Usage: node scripts/alt_text_docx.js   (from the revised folder)  ->  alt_text_figures_tables.docx
const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType } = require("docx");

const root = path.resolve(__dirname, "..");
const rev = JSON.parse(fs.readFileSync(path.join(root, "paper_values_rev.json"), "utf8")).macros;
const old = {};
for (const line of fs.readFileSync(path.join(root, "paper_values.tex"), "utf8").split("\n")) {
  const m = line.match(/^\\newcommand\{\\(\w+)\}\{(.*)\}\s*$/);
  if (m) old[m[1]] = m[2];
}
const R = (k) => { if (!(k in rev)) throw new Error("missing macro " + k); return rev[k].value; };
const O = (k) => { if (!(k in old)) throw new Error("missing macro " + k); return old[k]; };
const ratios = ["Ten", "Twenty", "Thirty", "Forty", "Seventy", "OneHundred"].map((t) => parseFloat(O("ratioP" + t)));

const items = [
  ["Figure 1",
   "Two-part schematic of how the mapping Liouville operator couples Hermite orders. (a) Two ladders of Hermite orders 0, 2, 4 and 6, " +
   "one for the full operator and one for its Poisson bracket approximation, with the physical orders 0 to 2 shaded. For the full operator, " +
   "a loop marks couplings that keep the order, a downward arrow marks couplings that lower it by two, and two upward arrows with weights " +
   "+1/4 (force) and -1/4 (excess coupling) are labelled as cancelling. For the Poisson bracket approximation, the downward arrow is labelled " +
   "'back reaction altered', an upward arrow from order 2 to order 4 is labelled 'leak', and a dashed arrow continues upward. " +
   "(b) Two block-sparsity maps of the coefficient operators for two electronic states, target order against source order, coloured by " +
   "whether a block keeps the order, lowers it by two or raises it by two; only the Poisson bracket map contains blocks that raise the order " +
   "out of the physical orders."],
  ["Figure 2",
   "Two panels for the dual avoided crossing. (a) Physical-sector residual of the Hermite-coefficient propagation against time in units of " +
   "the final time, on a logarithmic scale, for the incident momenta 10, 20, 30, 40, 70 and 100 atomic units, with a dashed line at the " +
   "requested tolerance per time substep. (b) Absolute differences of the final population of diabatic state 2 between pairs of " +
   "calculations against incident momentum, on a logarithmic scale: PBME versus QCLE, with two-standard-error bars; PF-CCT versus QCLE, " +
   "as filled diamonds where the difference is resolved and open triangles at the difference plus two standard errors where it is not; " +
   "QCLE versus full quantum dynamics; and the Strang solution versus the QCLE. Crosses mark the uncertainty of the quantum reference. " +
   `The PBME-QCLE difference exceeds the QCLE-quantum difference at every momentum, by factors between ${Math.min(...ratios)} and ${Math.max(...ratios)}.`],
  ["Figure 3",
   "Populations against time, in units of the final time, for the six incident momenta, each with three stacked panels: diabatic " +
   "populations, adiabatic populations, and the absolute deviation of the population of diabatic state 2 from the quantum result on a " +
   "logarithmic scale. Full quantum dynamics is a black line; the QCLE from the Hermite-coefficient propagation and from the Strang " +
   "splitting are circles and triangles; the projected-density PBME is a thick line with a two-standard-error band; the focused PBME is " +
   "dash-dotted; PF-CCT is shown at tenths of the final time as squares with two-standard-error bars. The QCLE markers lie on the quantum " +
   "curves. At the lowest momentum the PBME population of state 2 ends below zero, and at most times the deviation of the PBME from the " +
   "quantum result is larger than that of the QCLE."],
  ["Figure 4",
   "Same layout and symbols as Figure 3 for the electronic coherence: the real part and the imaginary part of the off-diagonal element of " +
   "the electronic density matrix, and the modulus of their deviation from the quantum result on a logarithmic scale, against time for the " +
   "six incident momenta."],
  ["Figure 5",
   "Phase-space densities at the final time for incident momenta 20 and 30 atomic units. Four columns show the diagonal densities of " +
   "states 1 and 2 at each momentum as colour maps over bath position (horizontal) and bath momentum (vertical), with positive values in " +
   "red and negative values in blue. Rows from the top: full quantum dynamics, QCLE from the Hermite-coefficient propagation, and PBME on " +
   "phase-space cells. A bottom row shows the momentum distributions obtained from each column for the three calculations, with dotted " +
   "vertical lines at the asymptotic momenta of the two surfaces."],
  ["Figure 6",
   "(a) Fourth-order defect rate against time in units of the final time, on a logarithmic scale, for the six incident momenta; each curve " +
   "rises to a maximum during the passage through the interaction region and then falls. (b) Peak value of the defect rate and the PBME " +
   "error, both relative to their values at incident momentum 40 atomic units and diabatic coupling 0.015, against incident momentum. " +
   "(c) The same two quantities against the diabatic coupling at incident momentum 40 atomic units; a triangle marks an upper bound on an " +
   "unresolved PBME error."],
  ["Figure 7",
   "Conical intersection at the top of a double-well barrier. (a) Potential energy along the double-well coordinate: two diabatic curves " +
   "at zero transverse displacement (solid and dashed) and two adiabatic curves at the initial transverse displacement, forming a double " +
   "well whose barrier top coincides with the intersection, together with the initial probability density of the wave packet in the left " +
   "well. (b)-(d) Population of diabatic state 2 and the real and imaginary parts of the electronic coherence against time for exact " +
   "quantum dynamics (black line), the QCLE reference (blue line with an uncertainty band), PBME (orange line), PF-PBME (purple line) and " +
   "PF-CCT (open squares for orbit sampling, filled squares for the conditional estimator, with two-standard-error bars); a vertical dotted " +
   `line marks t = ${R("revCIwindowT")} atomic units. (e)-(g) Errors of the same quantities relative to the QCLE reference, including that ` +
   `of exact quantum dynamics, with a grey band marking plus or minus ${R("revEps")}; PF-CCT is shown only where its estimate is certified.`],
  ["Figure 8",
   "Origin of the time horizon of the first-order correction. (a) Logarithm of the mean cube of the norm of the sensitivity matrix of the " +
   "trajectories against time for five cases: the conical-intersection model, the same model without electronic coupling, with the seam " +
   "moved away from the barrier top, with the PBME initial distribution, and with a harmonic potential along the double-well coordinate; a " +
   "dashed reference line has twice the instability exponent of the barrier top as its slope. The first four curves rise with nearly the " +
   "slope of the reference line; the harmonic case stays nearly flat. (b) Estimated tail index of the distribution of the orbit " +
   "corrections for three observables against time, falling below a dotted line at 2. (c) Ratio of the first-order term to the exact " +
   "quantum correction in a reduced double-well model against time in units of the inverse instability exponent, with quadrature " +
   `uncertainty bars: ${R("revLeanRatioA")}, ${R("revLeanRatioB")}, ${R("revLeanRatioC")} and ${R("revLeanRatioD")} at the four times shown.`],
  ["Table I",
   "Table with one row per incident momentum (10, 20, 30, 40, 70 and 100 atomic units) listing, for the Hermite-coefficient propagation " +
   "of the dual avoided crossing, the initial width of the wave packet, the final time, the number of bath grid points, the position and " +
   "momentum ranges of the box, the number of exponential substeps and the wall time in hours."],
  ["Table II",
   "Table with one row per incident momentum giving the final population of diabatic state 2 from full quantum dynamics, the QCLE, the " +
   "projected-density PBME and the focused PBME; the error of the QCLE relative to quantum dynamics and the error of the PBME relative to " +
   `the QCLE; and the ratio of the two errors, which ranges from ${Math.min(...ratios)} to ${Math.max(...ratios)}.`],
  ["Table III",
   "Table of the errors of the population of diabatic state 2 relative to the QCLE, in units of one thousandth, at four times for each of " +
   `the six incident momenta (${R("revTullyCells")} rows): projected-density PBME, PF-PBME, and PF-CCT with its standard error, followed by ` +
   `the accuracy category of PF-CCT. PF-CCT is accurate in ${R("revTullyCatA")} rows, in error in ${R("revTullyCatB")} and unresolved in ${R("revTullyCatU")}.`],
  ["Table IV",
   "Table of the wall time in hours and the peak memory in gigabytes of each calculation for the conical-intersection model: exact " +
   "quantum dynamics on four grids, the QCLE on the finest grid, the Hermite-coefficient propagation on two grids, PBME, PF-PBME, and " +
   `PF-CCT with orbit sampling and with the conditional estimator. The QCLE on the finest grid takes ${R("revCostQXh")} hours, the PF-CCT ` +
   `orbits ${R("revCostPQh")} hours.`],
];

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Alternative text for figures and tables")] }),
  new Paragraph({ children: [new TextRun({ text: "Manuscript JCP26-AR-04679 (revised): Exact Gaussian–Hermite closure of the mapping " +
    "quantum–classical Liouville equation and closure-corrected trajectories. S. Nikzat, A. Nassimi and R. Modak Parai.", italics: true })] }),
];
for (const [h, t] of items) {
  children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(h)] }));
  children.push(new Paragraph({ children: [new TextRun(t)] }));
}
const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 22 }, paragraph: { spacing: { after: 160, line: 276 } } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: "Arial", size: 32, bold: true }, paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: "Arial", size: 24, bold: true }, paragraph: { spacing: { before: 240, after: 80 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
               children }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(root, "alt_text_figures_tables.docx"), b); console.log("wrote alt_text_figures_tables.docx"); });
