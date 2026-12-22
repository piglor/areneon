/** How often results were asked for and how often one had to be made, and how many are held now. A diagnostic: never part of a record. */
export interface MemoCounts {
  readonly asked: number;
  readonly made: number;
  readonly held: number;
}

/**
 * The values of a pure function for its most recently used keys, at most `limit` of them. Reading or storing a key makes it the
 * newest; the oldest goes first. A value that was dropped is made again, so what a caller gets never depends on the limit.
 */
export class Recent<V> {
  readonly #kept = new Map<string, V>();
  readonly #limit: number;
  #asked = 0;
  #made = 0;
  constructor(limit: number) {
    this.#limit = limit;
  }

  counts(): MemoCounts {
    return { asked: this.#asked, made: this.#made, held: this.#kept.size };
  }

  of(key: string, make: () => V): V {
    this.#asked += 1;
    let value = this.#kept.get(key);
    if (value === undefined) {
      this.#made += 1;
      value = make();
    } else this.#kept.delete(key);
    this.#kept.set(key, value);
    if (this.#kept.size > this.#limit) this.#kept.delete(this.#kept.keys().next().value as string);
    return value;
  }
}
