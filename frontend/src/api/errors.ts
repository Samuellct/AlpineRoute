// echec d'un appel : un code stable du serveur, traduit ici
import { t, tCode } from '../i18n'

export class ApiError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
  }
}

// phrases du serveur qui portent une valeur (km du blocage, champ refuse) : plus utiles que les notres
const DETAILED = new Set(['no_route', 'grid_too_large', 'invalid_input', 'invalid_line', 'bbox_too_large'])

const BY_STATUS: Record<number, string> = {
  404: 'not_found', 413: 'body_too_large', 422: 'invalid_input', 429: 'busy', 502: 'unreachable', 503: 'unreachable', 504: 'unreachable',
}

export function codeText(code: string | undefined, detail?: unknown): string {
  if (code && DETAILED.has(code) && typeof detail === 'string' && detail) return detail
  return tCode('errors', code) ?? t('errors.internal_error')
}

// corps d'une reponse d'erreur : {code, detail} chez nous, liste chez fastapi, html chez nginx
export function failure(status: number, body: unknown): ApiError {
  const { code, detail } = (typeof body === 'object' && body !== null ? body : {}) as { code?: unknown; detail?: unknown }
  if (typeof code === 'string') return new ApiError(code, codeText(code, detail))
  const guess = BY_STATUS[status] ?? 'internal_error'
  return new ApiError(guess, codeText(guess))
}

export function errorText(e: unknown): string {
  return e instanceof ApiError ? e.message : t('errors.unreachable')
}
