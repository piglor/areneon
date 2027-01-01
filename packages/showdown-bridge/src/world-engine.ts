// The engine objects the world builder touches, narrowed here so the shared engine types stay as they are.

export interface EffectState {
  duration?: number;
  stage?: number;
  move?: string;
  [key: string]: unknown;
}

export interface ActiveMoveLike {
  id: string;
}

export interface WMon {
  name: string;
  hp: number;
  maxhp: number;
  status: string;
  statusState: EffectState;
  fainted: boolean;
  isActive: boolean;
  level: number;
  gender: string;
  item: string;
  itemState: EffectState;
  ability: string;
  abilityState: EffectState;
  baseAbility: string;
  boosts: Record<string, number>;
  species: { id: string; isMega?: boolean };
  moveSlots: { id: string; pp: number; maxpp: number }[];
  storedStats: Record<string, number>;
  volatiles: Record<string, EffectState>;
  activeTurns: number;
  activeMoveActions: number;
  lastMoveTargetLoc?: number;
  moveThisTurnResult?: boolean | null;
  lastMove: ActiveMoveLike | null;
  lastMoveUsed: ActiveMoveLike | null;
  canMegaEvo: unknown;
  side: WSide;
  set: { item: string };
  faint(): unknown;
  ignoringItem(): boolean;
  setStatus(status: string, source: null, sourceEffect: null, ignoreImmunities: boolean): unknown;
  sethp(hp: number): unknown;
  deductPP(move: string, amount: number): number;
  formeChange(species: string, source: null, isPermanent: boolean): unknown;
  setType(types: string[]): boolean;
  addVolatile(id: string, source?: WMon | null, sourceEffect?: null): unknown;
  getHealth(): { shared: string };
}

export interface WSide {
  id: string;
  pokemon: WMon[];
  active: unknown[];
  totalFainted: number;
  faintedThisTurn: WMon | null;
  faintedLastTurn: WMon | null;
  activeRequest: unknown;
  addSideCondition(id: string, source: WMon): unknown;
  sideConditions: Record<string, (EffectState & { layers?: number }) | undefined>;
}

export interface WBattle {
  sides: WSide[];
  ended: boolean;
  turn: number;
  activeMove: ActiveMoveLike | null;
  field: {
    weather: string;
    weatherState: EffectState;
    terrain: string;
    terrainState: EffectState;
    setWeather(id: string, source: WMon): unknown;
    clearWeather(): unknown;
    setTerrain(id: string, source: WMon): unknown;
    clearTerrain(): unknown;
    addPseudoWeather(id: string, source: WMon): unknown;
    pseudoWeather: Record<string, EffectState | undefined>;
  };
  actions: { runMegaEvo(pokemon: WMon): boolean };
  dex: {
    conditions: { get(id: string): { exists: boolean; effectType: string; durationCallback?(this: WBattle, target: WMon, source: WMon, effect: null): number } };
    items: { get(id: string): { exists: boolean; isChoice?: boolean } };
    abilities: { get(id: string): { onDeductPP?: unknown } };
    moves: { get(id: string): { id: string; exists: boolean } };
    getActiveMove(id: string): ActiveMoveLike;
  };
  queue: { list: unknown[] };
  initEffectState(state: { id: string; target: WMon }): EffectState;
  singleEvent(event: string, effect: unknown, state: EffectState, target: WMon, source: null, sourceEffect: null): unknown;
  resolveFaints?(): unknown;
  faintMessages?(): unknown;
  endTurn(): void;
}

/** What the engine says an id is (`Weather`, `Terrain`, `Status`, `Condition`), or `none` for an id it does not have. */
export const conditionKind = (battle: WBattle, id: string): string => {
  const found = battle.dex.conditions.get(id);
  return found.exists ? found.effectType : "none";
};

/**
 * Whether an ability keeps a state of its own, which its handlers assign as it works (Unnerve: that it has begun): given to a Pokemon in a
 * copied position, it would lack that state. Read from the engine's own handlers, so no list of abilities is kept here.
 */
export const keepsState = (battle: WBattle, ability: string): boolean =>
  Object.values(battle.dex.abilities.get(ability)).some((handler) => typeof handler === "function" && /\beffectState\.\w+ = /.test(String(handler)));

/** The position letter of an active slot (`a`, `b`, ...), as the protocol names it. */
export const slotLetter = (position: number): string => String.fromCharCode(97 + position);

export const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");
export const STAGES = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"] as const;
