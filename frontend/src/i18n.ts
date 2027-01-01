// textes affiches : ceux du premier ecran dans locales/fr.json, ceux des ecrans charges a la demande dans fr.more.json
import fr from './locales/fr.json'

export type TextKey = keyof typeof fr | keyof typeof import('./locales/fr.more.json')
export const texts: Record<string, string> = { ...fr }

// {nom} dans le texte -> valeur
export function t(key: TextKey, values: Record<string, string | number> = {}): string {
  return texts[key].replace(/\{(\w+)\}/g, (all, name) => String(values[name] ?? all))
}

// code recu du serveur -> texte, undefined s'il est inconnu ici
export function tCode(family: 'errors' | 'reasons' | 'steps', code: string | undefined): string | undefined {
  return texts[`${family}.${code}`]
}
