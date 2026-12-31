// textes affiches : tout est dans locales/fr.json, une autre langue serait un fichier de plus
import fr from './locales/fr.json'

export type TextKey = keyof typeof fr
const texts: Record<string, string> = fr

// {nom} dans le texte -> valeur
export function t(key: TextKey, values: Record<string, string | number> = {}): string {
  return texts[key].replace(/\{(\w+)\}/g, (all, name) => String(values[name] ?? all))
}

// code recu du serveur -> texte, undefined s'il est inconnu ici
export function tCode(family: 'errors' | 'layers' | 'reasons' | 'steps', code: string | undefined): string | undefined {
  return texts[`${family}.${code}`]
}
