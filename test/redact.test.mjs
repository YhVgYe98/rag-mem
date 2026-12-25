import test from "node:test";
import assert from "node:assert/strict";
import { redactSecrets } from "../lib/redact.mjs";

test("redacts bearer, vendor tokens and assigned secrets", () => {
  const text = [
    "Authorization: Bearer abcdef1234567890",
    "key sk-1234567890abcdefXYZ",
    "token ghp_abcdefghijklmnopqrstuvwxyz123456",
    "OPENCODE_SERVER_PASSWORD=secret-value",
    "api_key: deadbeefcafe",
  ].join("\n");
  const out = redactSecrets(text);
  assert.doesNotMatch(out, /abcdef1234567890|sk-1234567890abcdefXYZ|ghp_abcdefghijklmnopqrstuvwxyz123456|secret-value|deadbeefcafe/);
  assert.match(out, /Bearer \[REDACTED\]/);
  assert.match(out, /password\s*=\s*\[REDACTED\]/i);
});

test("redacts a private key block", () => {
  const text = "before\n-----BEGIN RSA PRIVATE KEY-----\nMIIEabc\n-----END RSA PRIVATE KEY-----\nafter";
  assert.equal(redactSecrets(text), "before\n[REDACTED PRIVATE KEY]\nafter");
});

test("leaves ordinary text alone", () => {
  const text = "eMMC HS200 的 PHY 寄存器改成 0x244，串口是 CH2。";
  assert.equal(redactSecrets(text), text);
  assert.equal(redactSecrets(""), "");
  assert.equal(redactSecrets(undefined), undefined);
});
