import { command } from './command.mjs';
import { decision, snapshot, state, summary } from './observe.mjs';

export class Session {
  books = new Map();

  constructor(Book, grid) {
    this.Book = Book;
    this.grid = grid;
  }

  async apply(event, index) {
    const execute = command(event, index, this.grid);
    const { symbol, op } = event;
    const fresh = !this.books.has(symbol);
    if (fresh) this.books.set(symbol, new this.Book(symbol));
    const result = decision(symbol, await execute(this.books.get(symbol)), this.grid);
    const lookup = fresh && op !== 'new' && op !== 'clear';
    const view = await this.read(lookup ? symbol : null);
    return { type: 'observation', index, ...result, ...summary(view) };
  }

  async read(lookup = null) {
    const books = [];
    for (const [symbol, book] of this.books) {
      const view = snapshot(symbol, await book.snapshot(), this.grid);
      // A first lookup of an absent order creates no canonical book. Check
      // the native state first so mutations on rejection stay observable.
      if (symbol === lookup && !view.bids.length && !view.asks.length) {
        this.books.delete(symbol);
        await book.close?.();
      } else {
        books.push(view);
      }
    }
    return state(books);
  }

  async close() {
    let failure;
    for (const [symbol, book] of this.books) {
      this.books.delete(symbol);
      try {
        await book.close?.();
      } catch (error) {
        failure ??= new Error(`close ${symbol}: ${error}`);
      }
    }
    if (failure) throw failure;
  }
}
