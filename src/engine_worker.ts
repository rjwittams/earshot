// The model worker: runs the speech and voice models off the page's thread, so the page stays smooth while they work.
import { ModelHost } from "./host.ts";
import { serve } from "./rpc.ts";

serve(self as unknown as Worker, new ModelHost());
