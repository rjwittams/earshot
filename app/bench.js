// Dev helper: window.bench(names) feeds test clips through the UI and collects stats.
window.bench = async (names) => {
  const $ = (id) => document.getElementById(id);
  for (let i = 0; i < 120 && !/ready|Could not/.test($("modelStatus").textContent); i++) await new Promise((r) => setTimeout(r, 500));
  const res = [$("modelStatus").textContent];
  for (const n of names) {
    const b = await (await fetch("samples/" + n)).blob();
    const dt = new DataTransfer();
    dt.items.add(new File([b], n, { type: "audio/wav" }));
    $("file").files = dt.files;
    $("file").dispatchEvent(new Event("change"));
    await new Promise((r) => setTimeout(r, 300));
    for (let i = 0; i < 240 && !/Done|failed/.test($("status").textContent); i++) await new Promise((r) => setTimeout(r, 250));
    res.push($("out").textContent.slice(0, 60) + " | " + $("stats").textContent);
  }
  return res;
};

// Dev helper: window.fakeMic(url) makes getUserMedia return a stream that plays that audio file
// (followed by silence), so live mode can be tested without a microphone.
window.fakeMic = (url) => {
  navigator.mediaDevices.getUserMedia = async () => {
    const ctx = new AudioContext();
    const buf = await ctx.decodeAudioData(await (await fetch(url)).arrayBuffer());
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const dest = ctx.createMediaStreamDestination();
    src.connect(dest);
    src.start(ctx.currentTime + 1); // give the capture worklet time to load
    window.fakeMicDone = new Promise((r) => (src.onended = r));
    return dest.stream;
  };
};
