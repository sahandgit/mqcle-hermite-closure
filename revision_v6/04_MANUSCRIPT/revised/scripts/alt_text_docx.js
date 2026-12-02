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

const plain = (x) => String(x).replace(/\\times\s*10\^\{(-?\d+)\}/g, " × 10^$1").replace(/[{}$\\]/g, "");
if (R("revMethodNeed") !== R("revMethodToward")) throw new Error("alt text of Figure 3 says 'in all' cases");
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
   "How PF-PBME and PF-CCT work. (a) Two circles in the phase planes of the two mapping oscillators: the occupied oscillator starts on the " +
   "circle of action three halves and the unoccupied one on the circle of action one quarter; four coloured points a quarter turn apart on " +
   "the second circle form one orbit. (b) Schematic of the first-order correction: a curved PBME trajectory from its starting point " +
   "through the point reached at time s, marked by a square where a dashed arc indicates the action of the excess coupling, to the point " +
   "reached at time t, with the formula of the corrected average below; the correction adds the resulting changes of the observable at " +
   "time t over s and over the trajectories. (c) Scatter plot of the correction applied by PF-CCT against the correction " +
   "needed to bring PF-PBME to the QCLE for the dual avoided crossing, for four observables at ten times for each of the six incident " +
   `momenta, coloured by momentum, with two-standard-error bars and a grey band of plus or minus ${R("revEps")} about the diagonal; the ` +
   `points follow the diagonal, and in all ${R("revMethodToward")} cases in which the needed correction exceeds twice the tolerance the ` +
   `applied correction moves the estimate toward the QCLE. (d) The same for the conical-intersection model up to t = ${R("revCIwindowT")}, ` +
   "with open symbols for the orbit estimator and filled symbols for the conditional estimator."],
  ["Figure 3",
   "Two panels for the dual avoided crossing. (a) Physical-sector residual of the Hermite-coefficient propagation against time in units of " +
   "the final time, on a logarithmic scale, for the incident momenta 10, 20, 30, 40, 70 and 100 atomic units, with a dashed line at the " +
   "tolerance requested per time substep. (b) Absolute differences of the final population of diabatic state 2 between pairs of " +
   "calculations against incident momentum, on a logarithmic scale: PBME, PF-PBME and PF-CCT, each relative to the QCLE, with " +
   "two-standard-error bars and open triangles at the PF-CCT difference plus two standard errors where it is not resolved; the QCLE " +
   "relative to full quantum dynamics; the Strang solution relative to the QCLE; and crosses for the uncertainty of the quantum reference. " +
   `The PBME difference exceeds the QCLE-quantum difference at every momentum, by factors between ${Math.min(...ratios)} and ${Math.max(...ratios)}, ` +
   "and at every momentum the PF-PBME difference is smaller than the PBME difference and the PF-CCT difference smaller still."],
  ["Figure 4",
   "Populations of the dual avoided crossing against time, in units of the final time, for the six incident momenta, each with three " +
   "stacked panels: diabatic populations, adiabatic populations, and the error of the population of diabatic state 2 relative to the " +
   `QCLE on a scale that is linear within plus or minus ${R("revEps")} and logarithmic outside. Full quantum dynamics is a black line; ` +
   "the QCLE from the Hermite-coefficient propagation is shown as circles; the projected-density PBME is a thick line with a " +
   "two-standard-error band; PF-PBME (open diamonds) and PF-CCT (filled squares) are shown at tenths of the final time with " +
   "two-standard-error bars. In the error panels a black line gives the difference between quantum dynamics and the QCLE, a grey band " +
   "the tolerance, and the PBME error, taken relative to the Strang solution of the QCLE at shared instants, is an orange line with a " +
   "two-standard-error band and error bars near tenths of the final time. The QCLE markers lie on the quantum curves; at the lower momenta " +
   "the PBME errors lie far outside the grey band, and the PF-CCT symbols lie closest to zero."],
  ["Figure 5",
   "Leakage out of the physical sector for the dual avoided crossing, against time in units of the final time, for the six incident " +
   "momenta. (a) Fourth-order defect rate of the PBME on a logarithmic scale; each curve rises to a maximum during the passage through " +
   "the coupling region and then falls. (b) and (c) Closure bound for the population of diabatic state 2 from PF-PBME and from PF-CCT " +
   "trajectories at ten times per momentum, on a logarithmic scale, with 95 percent bootstrap intervals that are mostly smaller than the " +
   "symbols; the bounds grow during the passage and then level off. (d) Ratio of the squared PF-CCT bound to the squared PF-PBME bound " +
   "with 95 percent bootstrap intervals, where both bounds are certified and not negligible; a dashed line at one separates increased " +
   "from reduced leakage, and the points lie below it except at the lowest momentum."],
  ["Figure 6",
   "Conical intersection at the top of a double-well barrier. (a) Colour map of the lower adiabatic surface over the two nuclear " +
   "coordinates, with a star at the intersection on the barrier top and ellipses at one and two standard deviations of the initial wave " +
   "packet in the left well. (b) Potential energy along the double-well coordinate: two diabatic curves at zero transverse displacement, " +
   "two adiabatic curves at the initial transverse displacement, the initial density along this coordinate (shaded) and a dotted line at " +
   "the mean energy. (c) Population of the right well and of diabatic state 2 against time from full quantum dynamics and the QCLE. " +
   "(d) to (k) Colour maps of the quantum nuclear densities of diabatic state 1 (upper row) and state 2 (lower row) at times 121, 242, 330 " +
   "and 440 over contours of the lower adiabatic surface, showing the packet crossing the barrier into the right well and moving " +
   "back toward the left. (l) Marginal " +
   "distribution of state 1 along the double-well coordinate at time 440 from quantum dynamics and the QCLE, with an inset enlarging the " +
   "region where the QCLE marginal is negative. (m) Negative weights of the QCLE marginals of both states along the double-well position " +
   "and momentum against time: negligible early on, they grow after the packet has crossed the barrier and reach " +
   `${plain(R("revCInegOneXFourForty"))} for state 1 along the double-well coordinate at time 440.`],
  ["Figure 7",
   `Trajectory methods for the conical-intersection model up to t = 500. (a) to (c) Population of diabatic state 2 and the real and ` +
   "imaginary parts of the electronic coherence against time: exact quantum dynamics (black), the QCLE reference (blue, with an " +
   "uncertainty band), PBME (orange circles) and PF-PBME (purple diamonds) every 11 atomic time units, PF-CCT orbit estimates (open " +
   `green squares) while they are certified, up to t = ${R("revCIorbitCertLast")} for the coherences and ${R("revCIorbitCertLastMax")} for the ` +
   "population, and conditional estimates (filled green squares) from t = 242 to 330 and at 418, 440, 462 and 484; all with " +
   `two-standard-error bars. A dotted vertical line marks t = ${R("revCIwindowT")}. (d) to (f) Errors of the same quantities relative to the ` +
   `QCLE, including that of exact quantum dynamics, with a grey band marking plus or minus ${R("revEps")}; the PBME and PF-PBME errors ` +
   "leave the band early, the PF-CCT orbit estimates stay close to zero until about t = 300, after which their error bars grow quickly, " +
   "and the conditional " +
   `estimates after t = 400 have errors of at most ${R("revCondEmax")} thousandths.`],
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
   "Table with one row per incident momentum (10, 20, 30, 40, 70 and 100 atomic units) giving the final population of diabatic state 2 " +
   "of the dual avoided crossing from full quantum dynamics, the QCLE, the projected-density PBME, PF-PBME and PF-CCT, followed by the " +
   "error of the QCLE relative to quantum dynamics and the errors of PBME, PF-PBME and PF-CCT relative to the QCLE, with standard errors " +
   `in parentheses. The PBME error exceeds the QCLE error by factors between ${Math.min(...ratios)} and ${Math.max(...ratios)}, and the ` +
   "PF-CCT error is the smallest of the three trajectory errors at every momentum."],
  ["Table II",
   "Summary table with one row each for PBME, PF-PBME and PF-CCT. For the dual avoided crossing and for the conical-intersection model it " +
   "gives the mean and the largest absolute error relative to the QCLE, in units of one thousandth, of the population of diabatic state 2 " +
   "for the dual avoided crossing and of the population and both parts of the coherence for the conical-intersection model; " +
   "the numbers of estimates that are accurate, in error and unresolved (for the conical-intersection model also those not assessed), and " +
   `the cost in hours. For the dual avoided crossing the mean error falls from ${R("revSumDacMaePBME")} for PBME to ${R("revSumDacMaePFPBME")} ` +
   `for PF-PBME and ${R("revSumDacMaeCCT")} for PF-CCT; for the conical-intersection model from ${R("revSumCiMaePBME")} to ` +
   `${R("revSumCiMaePFPBME")} and ${R("revSumCiMaeCCT")}.`],
];

// AIP asks for alt text of one or two simple sentences, about 25-50 words, summarizing the key point without listing values;
// a longer description may be added. Each item below has a short alt text; the detailed text above is given as the long description.
const SHORT = {
  "Figure 1": "Schematic of how the mapping Liouville operator couples Hermite orders. For the full operator the two terms that would raise the " +
    "order cancel, so a density in the physical orders stays there; in the Poisson bracket approximation one raising term survives and the density leaks to higher orders.",
  "Figure 2": "How the trajectory methods work: trajectories start on two rings of fixed oscillator action, and a first-order term carries the " +
    "excess coupling along each trajectory. Scatter plots show that the correction applied by PF-CCT tracks the correction needed to reach the QCLE for both models.",
  "Figure 3": "Two logarithmic plots for the dual avoided crossing. The Hermite-coefficient propagation keeps its physical-sector residual at the " +
    "requested tolerance, and the error of the final population falls from PBME to PF-PBME to PF-CCT at every incident momentum.",
  "Figure 4": "Diabatic and adiabatic populations against time for six incident momenta of the dual avoided crossing, with errors relative to the QCLE " +
    "below each block. The QCLE follows exact quantum dynamics, the PBME errors leave the tolerance band at the lower momenta, and PF-CCT stays closest to zero.",
  "Figure 5": "Leakage out of the physical sector for the dual avoided crossing. The defect rate of the PBME peaks during the passage through the coupling " +
    "region, the closure bounds grow and then level off, and the bound of PF-CCT is smaller than that of PF-PBME except at the lowest momentum.",
  "Figure 6": "The conical-intersection model: the lower adiabatic surface with the intersection on top of a double-well barrier, potential curves, " +
    "quantum nuclear densities as the packet crosses the barrier and turns back, and negative weights of the QCLE marginals that grow after the crossing.",
  "Figure 7": "Population and coherence of the conical-intersection model up to t = 500 and their errors relative to the QCLE. The PBME and PF-PBME " +
    "errors leave the tolerance band early; PF-CCT stays close to the QCLE until about t = 300, after which its uncertainty grows.",
  "Figure 8": "Origin of the time horizon of the correction. The trajectory sensitivities grow at the rate set by the unstable barrier top with or without " +
    "the intersection, but not in a harmonic well; the corrections then acquire heavy tails, and in a reduced model the first-order term fails at later times.",
  "Table I": "Final population of diabatic state 2 of the dual avoided crossing at six incident momenta from all methods, with the errors relative to " +
    "the QCLE. The PBME errors are far larger than the QCLE error, and PF-CCT has the smallest trajectory error at every momentum.",
  "Table II": "Accuracy and cost of PBME, PF-PBME and PF-CCT relative to the QCLE for the dual avoided crossing and the conical-intersection model. " +
    "On both models the mean error falls from PBME to PF-PBME to PF-CCT.",
};
for (const [h] of items) {
  if (!(h in SHORT)) throw new Error("no short alt text for " + h);
  const w = SHORT[h].split(/\s+/).filter(Boolean).length;
  if (w < 25 || w > 50) throw new Error(`short alt text of ${h} has ${w} words`);
}

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Alternative text for figures and tables")] }),
  new Paragraph({ children: [new TextRun({ text: "Manuscript JCP26-AR-04679 (revised): Exact Gaussian–Hermite closure of the mapping " +
    "quantum–classical Liouville equation. S. Nikzat, A. Nassimi and R. Modak Parai.", italics: true })] }),
];
children.push(new Paragraph({ children: [new TextRun("Alt text for each figure and table of the main text, in order of appearance, " +
  "each followed by an optional long description. Alt text for the figures and tables of the supplementary material is given under " +
  "their captions in the supplementary material.")] }));
for (const [h, t] of items) {
  children.push(new Paragraph({ spacing: { before: 240, after: 80 }, keepNext: true,
    children: [new TextRun({ text: h + ": ", bold: true }), new TextRun(SHORT[h])] }));
  children.push(new Paragraph({ indent: { left: 360 },
    children: [new TextRun({ text: "Long description: ", italics: true }), new TextRun({ text: t, size: 20 })] }));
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
