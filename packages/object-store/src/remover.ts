// Deleting objects: the owner's side only, apart from the `ObjectStore` port,
// which has no delete, and from the package's index. A program that deletes
// imports this module by name (`@areneon/object-store/remover`); a test holds
// the list of those that do.

import { checkKey, type ObjectLayout } from "./object-store.ts";
import { type R2ClientOptions, refusalFor, sendDelete } from "./r2-client.ts";
import type { R2Settings } from "./r2-settings.ts";

export interface ObjectRemover {
  /** Delete the object at `key`: true when it is gone, false when the store keeps it (a bucket lock, or no permission). */
  remove(key: string): Promise<boolean>;
}

export class R2ObjectRemover implements ObjectRemover {
  readonly #settings: R2Settings;
  readonly #layout: ObjectLayout;
  readonly #options: R2ClientOptions;

  constructor(settings: R2Settings, layout: ObjectLayout, options: R2ClientOptions = {}) {
    this.#settings = settings;
    this.#layout = layout;
    this.#options = options;
  }

  async remove(key: string): Promise<boolean> {
    checkKey(this.#layout, key);
    const response = await sendDelete(this.#settings, key, this.#options);
    if (response.ok || response.status === 404) return true;
    if (response.status === 403 || response.status === 409) return false;
    throw refusalFor(response.status);
  }
}
