import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, "package.json"), "utf8"));

test("package manifest follows the standard DSH bundle plugin layout", () => {
  assert.equal(pkg.name, "rag-mem");
  assert.equal(pkg.type, "module");
  assert.equal(pkg.main, "lib/index.js");
  assert.equal(pkg.dsh?.bundle?.patch, "./cordis.patch.yml");
  assert.equal(pkg.dsh?.client?.platform, "web");
  assert.ok(Array.isArray(pkg.dsh?.client?.inject));
  for (const dep of [
    "@deepseek-ai/dsh-client-locale",
    "@deepseek-ai/dsh-client-ui-layout",
    "@deepseek-ai/dsh-client-ui-sidebar",
  ]) {
    assert.ok(pkg.dsh.client.inject.includes(dep), "client inject must include " + dep);
  }
  assert.equal(typeof pkg.engines?.dsh, "string");
  assert.match(pkg.engines.dsh, /^\^?0\.3\./);
  assert.equal(pkg.exports?.["."], "./lib/index.js");
  assert.equal(pkg.exports?.["./client"], "./lib/client.js");
  assert.equal(pkg.exports?.["./cordis.patch.yml"], "./cordis.patch.yml");
  assert.equal(pkg.exports?.["./package.json"], "./package.json");
  assert.equal(pkg.exports?.["./locale/*.json"], "./locale/*.json");
  assert.equal(pkg.exports?.["./icon"], "./icon.svg");
});

test("bundle patch inserts rag-mem and enables designVersion 2", () => {
  const patch = fs.readFileSync(path.join(ROOT, "cordis.patch.yml"), "utf8");
  assert.match(patch, /- insert:/);
  assert.match(patch, /id:\s+rag-mem/);
  assert.match(patch, /name:\s+rag-mem/);
  assert.match(patch, /designVersion:\s*2/);
  assert.doesNotMatch(patch, /@local\//);
});

test("bundle display metadata and icon are complete", () => {
  for (const lang of ["en", "zh"]) {
    const locale = JSON.parse(fs.readFileSync(path.join(ROOT, "locale", lang + ".json"), "utf8"));
    assert.equal(typeof locale.meta?.title, "string");
    assert.ok(locale.meta.title.trim().length > 0, "title required for " + lang);
    assert.equal(typeof locale.meta?.description, "string");
    assert.ok(locale.meta.description.trim().length > 40, "description required for " + lang);
    if (locale.meta.detail !== undefined) {
      assert.ok(fs.existsSync(path.join(ROOT, locale.meta.detail)), "detail document must exist");
    }
  }
  const icon = fs.readFileSync(path.join(ROOT, "icon.svg"), "utf8");
  assert.match(icon, /^<svg[\s>]/);
  assert.match(icon, /viewBox="0 0 36 36"/);
  assert.doesNotMatch(icon, /<text[\s>]|<script|<style|<image|foreignObject|\son\w+=/i);
  assert.ok(Buffer.byteLength(icon) <= 256 * 1024);
  if (pkg.icon !== undefined) {
    assert.ok(fs.existsSync(path.join(ROOT, pkg.icon)), "declared icon must exist");
  }
});

test("files includes runtime modules and bundle resources", () => {
  const files = pkg.files ?? [];
  for (const required of [
    "lib",
    "scripts",
    "docs",
    "models.lock.json",
    "cordis.patch.yml",
    "icon.svg",
    "locale/*.json",
    "README.md",
    "VERSION.txt",
  ]) {
    assert.ok(files.includes(required), "files must include " + required);
  }
});

test("client bundle registers under the package name and rag-mem panel route", async () => {
  const client = fs.readFileSync(path.join(ROOT, "lib/client.js"), "utf8");
  const { PANEL_PATH } = await import("../lib/panel.mjs");
  assert.equal(PANEL_PATH, "/rag-mem/panel/api");
  assert.match(client, /window\.__ModuleLoader__\.load\(\{\s*id:\s*'rag-mem'/);
  assert.match(client, /const API = '\/rag-mem\/panel\/api';/);
  assert.doesNotMatch(client, /dsh-memory/);
});

test("package identity is rag-mem in VERSION.txt and default model cache", async () => {
  const versionTxt = fs.readFileSync(path.join(ROOT, "VERSION.txt"), "utf8");
  assert.match(versionTxt, new RegExp("^name: rag-mem$", "m"));
  const escaped = pkg.version.replaceAll(".", "\\.");
  assert.match(versionTxt, new RegExp("^version: " + escaped + "$", "m"));
  const { normalizeConfig } = await import("../lib/config.mjs");
  const cfg = normalizeConfig({});
  assert.equal(cfg.modelsDir, path.join(os.homedir(), ".cache/rag-mem/models"));
});
