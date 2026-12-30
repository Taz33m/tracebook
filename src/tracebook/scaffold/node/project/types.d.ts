// Shared by the JavaScript hooks and optional TypeScript implementations.
export type At = { index: bigint, timestampNs: bigint | null };
export type Limit = {
  id: bigint, side: 'BUY' | 'SELL', ticks: bigint, lots: bigint, owner: bigint
};
export type Change = { id: bigint, ticks: bigint | null, lots: bigint | null };
export type Fill = { buyId: bigint, sellId: bigint, ticks: bigint, lots: bigint };
export type Reply =
  | { status: 'applied', fills: Fill[] }
  | { status: 'rejected', reason: string };
export type Result<T = Reply> = T | Promise<T>;

export interface Hooks {
  submit(order: Limit, at: At): Result;
  cancel(id: bigint, at: At): Result;
  reduce(id: bigint, by: bigint, at: At): Result;
  replace(change: Change, at: At): Result;
  clear(at: At): Result;
  snapshot(): Result<Limit[]>;
  close?(): Result<void>;
}
