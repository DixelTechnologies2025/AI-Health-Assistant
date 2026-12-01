import { marked } from 'marked';

export function formatMarkdown(text: string): string {
  const cleaned = text
    .replace(/^[ \t]*(?:\d+[.)]|[-*+])[ \t]*$/gm, '')
    .replace(/\n[ \t]*\n(?=[ \t]*(?:[-*+]|\d+[.)])\s)/g, '\n');

  const html = marked.parse(cleaned, {
    async: false,
    breaks: true,
    gfm: true,
  }) as string;

  return html
    .replace(/<li>\s*(?:<br\s*\/?>\s*)*<\/li>/gi, '')
    .replace(/<ol>\s*<\/ol>/gi, '')
    .replace(/<ul>\s*<\/ul>/gi, '');
}
