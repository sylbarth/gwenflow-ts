import { randomBytes } from "node:crypto";

let lastTimestamp = -1;
let lastCounter = 0n;
const MAX_COUNTER = 0x3ff_ffff_ffffn;

/** A time-sortable UUIDv7, monotonic within the process (RFC 9562, method 1). */
export function newId(): string {
  const random = randomBytes(10);
  const freshCounter = (BigInt(`0x${random.toString("hex")}`) >> 32n) & 0x1ff_ffff_ffffn;
  let timestamp = Date.now();
  if (timestamp > lastTimestamp) {
    lastCounter = freshCounter;
  } else {
    timestamp = lastTimestamp;
    lastCounter += 1n;
    if (lastCounter > MAX_COUNTER) {
      timestamp += 1;
      lastCounter = freshCounter;
    }
  }
  lastTimestamp = timestamp;

  const value =
    (BigInt(timestamp) << 80n) |
    (0x7n << 76n) |
    ((lastCounter >> 30n) << 64n) |
    (0x2n << 62n) |
    ((lastCounter & 0x3fff_ffffn) << 32n) |
    BigInt(random.readUInt32BE(6));
  const hex = value.toString(16).padStart(32, "0");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function newCallId(): string {
  return `call_${randomBytes(12).toString("hex")}`;
}
