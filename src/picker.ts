// A dropdown list that can hold actions as well as choices (the media menu's "Open a file…"), which a native
// <select> can't do reliably: opening a file dialog has to happen inside the click that asked for it.
// Keyboard: Enter, Space or the arrow keys open it; arrows move; Enter or Space picks; Escape or Tab closes.
import { keepInView } from "./popup.ts";

/** A choice, or an action (opening a file) when `action` is set. */
export interface PickerItem {
  id: string;
  label: string;
  note?: string;
  action?: boolean;
}
export interface PickerGroup {
  label?: string;
  items: PickerItem[];
}
export interface PickerOptions {
  label?: string;
  onPick?: (id: string) => void;
  onAction?: (id: string) => void;
}

let count = 0;

export class Picker {
  button: HTMLButtonElement;
  label: string;
  onPick: PickerOptions["onPick"];
  onAction: PickerOptions["onAction"];
  items: (PickerItem & { el: HTMLDivElement })[] = [];
  value: string | null = null;
  active = -1;
  list: HTMLDivElement;

  /** button: the element that shows the current choice. onPick(id) for a choice, onAction(id) for an action. */
  constructor(button: HTMLButtonElement, { label = "", onPick, onAction }: PickerOptions = {}) {
    this.button = button; this.label = label; this.onPick = onPick; this.onAction = onAction;
    this.list = document.createElement("div");
    this.list.className = "picker-list";
    this.list.id = `picker${++count}`;
    this.list.setAttribute("role", "listbox");
    this.list.setAttribute("aria-label", label);
    this.list.tabIndex = -1;
    this.list.hidden = true;
    button.after(this.list);
    button.setAttribute("aria-haspopup", "listbox");
    button.setAttribute("aria-expanded", "false");
    button.setAttribute("aria-controls", this.list.id);
    button.onclick = () => (this.list.hidden ? this.open() : this.close());
    button.onkeydown = (e) => { if (["ArrowDown", "ArrowUp"].includes(e.key)) { e.preventDefault(); this.open(); } };
    this.list.onkeydown = (e) => this.key(e);
    addEventListener("pointerdown", (e) => {
      const target = e.target as Node | null; // a pointer event's target is a node
      if (!this.list.hidden && !this.list.contains(target) && !button.contains(target)) this.close(false);
    });
  }

  /** groups: [{ label, items: [{ id, label, note?, action? }] }]; value: the chosen id. */
  set(groups: PickerGroup[], value: string | null = this.value) {
    this.items = [];
    this.list.replaceChildren();
    for (const g of groups) {
      if (!g.items.length) continue;
      if (g.label) {
        const h = document.createElement("div");
        h.className = "picker-group";
        h.setAttribute("role", "presentation");
        h.textContent = g.label;
        this.list.append(h);
      } else if (this.items.length) {
        const hr = document.createElement("div");
        hr.className = "picker-sep";
        hr.setAttribute("role", "separator");
        this.list.append(hr);
      }
      for (const it of g.items) {
        const o = document.createElement("div");
        o.className = "picker-opt" + (it.action ? " action" : "");
        o.id = `${this.list.id}-${this.items.length}`;
        o.setAttribute("role", "option");
        o.textContent = it.label;
        if (it.note) { const n = document.createElement("small"); n.textContent = it.note; o.append(n); }
        const i = this.items.length;
        o.onpointermove = () => this.highlight(i);
        o.onclick = () => this.choose(i);
        this.items.push({ ...it, el: o });
        this.list.append(o);
      }
    }
    this.select(value);
  }
  select(id: string | null) {
    const it = this.items.find((x) => x.id === id && !x.action) || this.items.find((x) => !x.action);
    this.value = it?.id ?? null;
    for (const x of this.items) x.el.setAttribute("aria-selected", String(x.id === this.value && !x.action));
    this.button.querySelector(".picker-value")!.textContent = it?.label ?? ""; // the button holds a .picker-value
    this.button.setAttribute("aria-label", `${this.label}: ${it?.label ?? "none"}`);
  }
  set disabled(on: boolean) { this.button.disabled = on; if (on) this.close(false); }

  open() {
    if (this.button.disabled) return;
    this.list.hidden = false;
    keepInView(this.list);
    this.button.setAttribute("aria-expanded", "true");
    this.highlight(Math.max(0, this.items.findIndex((x) => x.id === this.value && !x.action)));
    this.list.focus();
  }
  close(focus = true) {
    if (this.list.hidden) return;
    this.list.hidden = true;
    this.button.setAttribute("aria-expanded", "false");
    if (focus) this.button.focus();
  }
  highlight(i: number) {
    this.active = i;
    this.items.forEach((x, k) => x.el.classList.toggle("active", k === i));
    const el = this.items[i]?.el;
    if (el) { this.list.setAttribute("aria-activedescendant", el.id); el.scrollIntoView({ block: "nearest" }); }
  }
  choose(i: number) {
    const it = this.items[i];
    if (!it) return;
    this.close();
    if (it.action) this.onAction?.(it.id);
    else { this.select(it.id); this.onPick?.(it.id); }
  }
  key(e: KeyboardEvent) {
    const n = this.items.length;
    if (e.key === "ArrowDown") this.highlight((this.active + 1) % n);
    else if (e.key === "ArrowUp") this.highlight((this.active - 1 + n) % n);
    else if (e.key === "Home") this.highlight(0);
    else if (e.key === "End") this.highlight(n - 1);
    else if (e.key === "Enter" || e.key === " ") this.choose(this.active);
    else if (e.key === "Escape") this.close();
    else if (e.key === "Tab") { this.close(false); return; }
    else return;
    e.preventDefault();
  }
}
