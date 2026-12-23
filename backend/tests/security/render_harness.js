// Runs the REAL markdown renderer (cut out of frontend/assets/app.js) and the REAL artifact-inline.js on
// hostile text, with a tiny DOM stand-in that only builds strings. Usage: node render_harness.js app.js
// artifact-inline.js < {"markdown":[...], "artifacts":[...]}  ->  {"markdown":[html...], "artifacts":[html...]}
"use strict";
const fs = require("fs");
const vm = require("vm");
const [appPath, artPath] = process.argv.slice(2);
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const escT = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const escA = (s) => escT(s).replace(/"/g, "&quot;");

class Node {
  constructor(tag, attrs = "", inner = "") { this.tagName = tag; this.raw = attrs; this.attrs = {}; this.kids = inner ? [inner] : []; this.style = {}; this.dataset = {}; this.handlers = {};
    const cls = new Set(); this.classList = { add: (c) => cls.add(c), remove: (c) => cls.delete(c), toggle() {}, contains: (c) => cls.has(c) }; }
  append(...k) { this.kids.push(...k.map((x) => (x instanceof Node ? x : escT(x)))); }
  appendChild(k) { this.append(k); return k; }
  after(k) { this.append(k); }
  removeChild(k) { this.kids = this.kids.filter((x) => x !== k); }
  remove() {}
  get firstChild() { return this.kids[0]; }
  get lastElementChild() { return [...this.kids].reverse().find((k) => k instanceof Node); }
  get childElementCount() { return this.kids.length; }
  set innerHTML(h) { this.kids = [String(h)]; }
  set textContent(t) { this.kids = [escT(t)]; }
  set className(c) { this.attrs.class = c; }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(ev, fn) { this.handlers[ev] = fn; }
  querySelector() { return new Node("span"); }
  querySelectorAll() { return []; }
  focus() {} scrollIntoView() {} click() { if (this.handlers.click) this.handlers.click({}); }
  html() {
    const extra = Object.entries({ ...this.attrs, ...Object.fromEntries(Object.entries(this.dataset).map(([k, v]) => ["data-" + k, v])) })
      .map(([k, v]) => ` ${k}="${escA(v)}"`).join("");
    return `<${this.tagName}${this.raw}${extra}>${this.kids.map((k) => (k instanceof Node ? k.html() : k)).join("")}</${this.tagName}>`;
  }
}
// The outer tag of our own templates is constant; everything inside stays raw so injected markup survives to the checker.
function el(html) {
  const m = String(html).trim().match(/^<([a-z0-9]+)((?:\s[^>]*)?)>([\s\S]*?)(?:<\/\1>)?$/i);
  if (!m) throw new Error("template not understood: " + html.slice(0, 80));
  return new Node(m[1], m[2].replace(/\/$/, ""), m[3]);
}
const all = (n, out = []) => { n.kids.forEach((k) => { if (k instanceof Node) { out.push(k); all(k, out); } }); return out; };

const app = fs.readFileSync(appPath, "utf8");
const cut = (from, to) => {
  const a = app.indexOf(from), b = app.indexOf(to, a);
  if (a < 0 || b < 0) throw new Error("app.js changed: marker not found: " + from);
  return app.slice(a, b);
};
const document = { createElement: (t) => new Node(t), head: new Node("head"), querySelector: () => null, getElementById: () => null };
const window = {};
const ctx = vm.createContext({ document, window, el, navigator: {}, setTimeout: () => 0, setInterval: () => 0, clearInterval() {},
  requestAnimationFrame: () => 0, iconHtml: () => "", toast() {}, console, encodeURIComponent });
vm.runInContext(cut("const esc = (s)", "function el(html)") + cut("// ---- rich, SAFE markdown renderer", "/* ---------------- model selector")
  + "\nwindow.md = renderMarkdown; window.esc = esc;", ctx);
window.ui = { el, esc: window.esc, md: window.md, iconHtml: () => "", iconBtn: () => new Node("button"), renderModelLabel: () => null,
  loadScript: () => new Promise(() => {}), toast() {} };
window.api = { get: () => new Promise(() => {}), post: () => new Promise(() => {}) };
vm.runInContext(fs.readFileSync(artPath, "utf8"), ctx);

const out = { markdown: input.markdown.map((s) => window.md(s).html()), artifacts: [] };
for (const a of input.artifacts) {
  const box = new Node("div");
  const ok = window.renderArtifactInline(box, a);
  const pages = [box.html()];
  // press every button once so hidden faces (answers, explanations, card backs) are rendered too
  if (a.kind === "quizzes" || a.kind === "flashcards") all(box).filter((n) => n.tagName === "button").forEach((b) => { b.click(); pages.push(box.html()); });
  out.artifacts.push({ ok, html: pages.join("\n") });
}
process.stdout.write(JSON.stringify(out));
