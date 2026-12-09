// The translation worker: Bergamot blocks the thread it runs on while it translates, so it gets its own.
import { Translator } from "./mt.ts";
import { serve } from "./rpc.ts";

serve(self as unknown as Worker, new Translator());
