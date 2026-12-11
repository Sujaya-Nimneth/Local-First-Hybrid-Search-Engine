export function normalize(input) {
  return input.trim().toLowerCase();
}

export class Tokenizer {
  constructor(separator) {
    this.separator = separator;
  }

  split(text) {
    return text.split(this.separator);
  }
}

const identity = (value) => value;
