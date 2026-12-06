/**
 * Languages a post can be written in.
 *
 * The default language has no prefix. A translation lives in a folder named
 * after its language, with the same file name, so the French version of
 * `src/content/blog/x.md` is `src/content/blog/fr/x.md`, its id is `fr/x`,
 * and it is served at `/blog/fr/x/`.
 */
export const DEFAULT_LANG = 'en';

export const LANGS = {
  en: { label: 'English', short: 'EN', locale: 'en-US' },
  fr: { label: 'Français', short: 'FR', locale: 'fr-CA' },
} as const;

export type Lang = keyof typeof LANGS;

interface UiStrings {
  skipToContent: string;
  language: string;
  discussion: string;
  citeHeading: string;
  citeIntro: string;
  toDark: string;
  toLight: string;
}

/** Short interface strings, per language. */
export const UI: Record<Lang, UiStrings> = {
  en: {
    skipToContent: 'Skip to content',
    language: 'Language',
    discussion: 'Discussion',
    citeHeading: 'Cite this post',
    citeIntro: 'If you would like to cite this post, you can use the following BibTeX entry:',
    toDark: 'Switch to dark theme',
    toLight: 'Switch to light theme',
  },
  fr: {
    skipToContent: 'Aller au contenu',
    language: 'Langue',
    discussion: 'Discussion',
    citeHeading: 'Citer ce post',
    citeIntro: 'Pour citer ce post, vous pouvez utiliser l’entrée BibTeX suivante :',
    toDark: 'Passer au thème sombre',
    toLight: 'Passer au thème clair',
  },
};

const LANG_PREFIX = /^([a-z]{2})\//;

function isLang(value: string): value is Lang {
  return value in LANGS;
}

/** The language of a content entry, read from the folder its id starts with. */
export function langOf(id: string): Lang {
  const match = id.match(LANG_PREFIX);
  return match && isLang(match[1]) ? match[1] : DEFAULT_LANG;
}

/** The id without its language folder: what the translations of one post share. */
export function baseSlug(id: string): string {
  const match = id.match(LANG_PREFIX);
  return match && isLang(match[1]) ? id.slice(match[0].length) : id;
}

/** Every entry that is a translation of `entry`, itself included, default language first. */
export function translationsOf<T extends { id: string }>(entries: T[], entry: T): T[] {
  const slug = baseSlug(entry.id);
  return entries
    .filter(other => baseSlug(other.id) === slug)
    .sort(
      (a, b) =>
        Number(langOf(a.id) !== DEFAULT_LANG) - Number(langOf(b.id) !== DEFAULT_LANG) ||
        langOf(a.id).localeCompare(langOf(b.id)),
    );
}
