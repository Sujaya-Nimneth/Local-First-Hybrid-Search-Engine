export interface SearchHit {
  path: string;
  score: number;
}

export class SearchIndex {
  private hits: SearchHit[] = [];

  constructor(private readonly name: string) {}

  add(hit: SearchHit): void {
    this.hits.push(hit);
  }

  best(limit: number): SearchHit[] {
    return this.hits.slice(0, limit);
  }
}

export function createIndex(name: string): SearchIndex {
  return new SearchIndex(name);
}

export const scoreOf = (hit: SearchHit): number => hit.score;
