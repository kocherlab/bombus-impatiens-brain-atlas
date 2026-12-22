/* Gene-search matching and ranking, kept free of the DOM so it can be tested in node
   (tests/test_gene_search.py runs it against viewer/gene_names.py, which mirrors it).

   A query and a gene's text are compared after the same folding: lower case, accents
   dropped (Krüppel -> kruppel), separators ignored (Kr-h1, krh1 and "KR H1" agree), and
   Greek letters read either as their Latin initial (oct-β2R = oct-b2R) or spelled out
   (oct-β2R = octbeta2R).

   Ranking, best first: the gene's own label, then an exact alias / fly ortholog / id,
   then a name starting with the query, then a word of the text starting with it, then
   any substring. Ties go to the shorter label, then list order. */
(function () {
  const L = { α: "a", β: "b", γ: "g", δ: "d", ε: "e", ζ: "z", η: "e", θ: "t", ι: "i", κ: "k", λ: "l", μ: "m",
    ν: "n", ξ: "x", ο: "o", π: "p", ρ: "r", σ: "s", ς: "s", τ: "t", υ: "u", φ: "f", χ: "c", ψ: "p", ω: "o" };
  const W = { α: "alpha", β: "beta", γ: "gamma", δ: "delta", ε: "epsilon", ζ: "zeta", η: "eta", θ: "theta",
    ι: "iota", κ: "kappa", λ: "lambda", μ: "mu", ν: "nu", ξ: "xi", ο: "omicron", π: "pi", ρ: "rho",
    σ: "sigma", ς: "sigma", τ: "tau", υ: "upsilon", φ: "phi", χ: "chi", ψ: "psi", ω: "omega" };
  const GREEK = /[α-ω]/g;
  const base = (s) => String(s == null ? "" : s).toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");
  const compact = (s) => s.replace(/[^a-z0-9]+/g, "");
  const spaced = (s) => s.replace(/[^a-z0-9]+/g, " ").trim();
  // the two foldings of one string: Greek as Latin initials, Greek spelled out
  function fold(s) {
    const t = base(s);
    return [t.replace(GREEK, (c) => L[c]), t.replace(GREEK, (c) => W[c])];
  }
  function query(raw) {
    const [a, b] = fold(raw);
    return { c: [compact(a), compact(b)], s: [spaced(a), spaced(b)] };
  }
  // names: the label first, then aliases, fly symbols and ids; hay: all the searchable text
  function prepare(names, hay) {
    const nm = names.map((t) => fold(t).map(compact));
    const hs = fold(hay).map(spaced);
    return { nm, hs };
  }
  function matches(p, q) {
    if (!q.c[0]) return true;
    for (let f = 0; f < 2; f++) {
      if (q.s[f] && p.hs[f].includes(q.s[f])) return true;
      if (q.c[f] && p.nm.some((n) => n[f].includes(q.c[f]))) return true;
    }
    return false;
  }
  function rank(p, q) {
    let best = 4;
    for (let f = 0; f < 2; f++) {
      const c = q.c[f];
      if (!c) continue;
      let r = 4;
      if (p.nm[0][f] === c) r = 0;
      else if (p.nm.some((n) => n[f] === c)) r = 1;
      else if (p.nm.some((n) => n[f].startsWith(c))) r = 2;
      else if ((" " + p.hs[f]).includes(" " + q.s[f])) r = 3;
      if (r < best) best = r;
    }
    return best;
  }
  const api = { fold, query, prepare, matches, rank };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else {
    window.BIMP = window.BIMP || {};
    BIMP.genesearch = api;
  }
})();
