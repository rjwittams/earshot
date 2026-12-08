// Dev helper: window.fakeMic(url) makes getUserMedia return a stream that plays that audio file
// (followed by silence), so live mode can be tested without a microphone.

interface Window {
  fakeMic: (url: string) => void;
  /** settles when the fake microphone's audio has finished playing */
  fakeMicDone?: Promise<unknown>;
}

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
