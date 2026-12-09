// Shapes shared across the app. Times are seconds; audio is 16 kHz mono Float32Array unless said otherwise.

/** A recognised word with its time in the audio. */
export interface Word {
  text: string;
  start: number;
  end: number;
  /** speaker id (an index into the session's speakers), once labelled */
  speaker?: number | null;
  /** the speaker is a live guess for a sentence still being spoken */
  guess?: boolean;
  /** no timing of its own yet: spread over its sentence */
  tent?: boolean;
}

/** A sentence (or chunk) of transcript. Committed segments have aligned words; pending ones may not. */
export interface Segment {
  start: number;
  end: number;
  text: string;
  words?: Word[];
  /** its words have been given speakers */
  speakersDone?: boolean;
  /** the language the model heard (or was told) */
  language?: string;
}

/** A word labelled with its text as written in the sentence, and when the next word starts. */
export interface LabelledWord extends Word {
  label: string;
  until: number;
}

/** What the transcriber returns for one chunk of audio (times from the chunk's start). */
export interface ChunkResult {
  text: string;
  words?: Word[];
  language?: string;
  timing?: Record<string, number>;
}

export interface TranscribeOptions {
  language?: string | null;
  mode?: string;
  timestamps?: boolean;
}

/** The part of the transcriber the live session and the speakers need. */
export interface ChunkTranscriber {
  transcribeChunk(audio: Float32Array, opts?: TranscribeOptions): Promise<ChunkResult>;
}

/** A voice-print model: a unit-length embedding of who is speaking. */
export interface VoiceEmbedder {
  embed(audio: Float32Array): Promise<Float32Array>;
  lastRunMs?: number;
}
