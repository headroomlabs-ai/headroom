'use strict';

/** Directory under `prebuilds/` that holds the addon for this machine. */
function platformKey() {
  const key = `${process.platform}-${process.arch}`;
  return process.platform === 'linux' && isMusl() ? `${key}-musl` : key;
}

function isMusl() {
  // Node reports the glibc it runs on, and nothing on musl.
  return !process.report.getReport().header.glibcVersionRuntime;
}

module.exports = { platformKey };
