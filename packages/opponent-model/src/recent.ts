/**
 * The values of a pure function for its most recently used keys, at most `limit` of them. Reading or storing a key makes it the
 * newest; the oldest goes first. A value that was dropped is made again, so what a caller gets never depends on the limit.
 */
export class Recent<V> {
  readonly #kept = new Map<string, V>();
  readonly #limit: number;
  constructor(limit: number) {
    this.#limit = limit;
  }

  get size(): number {
    return this.#kept.size;
  }

  of(key: string, make: () => V): V {
    let value = this.#kept.get(key);
    if (value === undefined) value = make();
    else this.#kept.delete(key);
    this.#kept.set(key, value);
    if (this.#kept.size > this.#limit) this.#kept.delete(this.#kept.keys().next().value as string);
    return value;
  }
}
