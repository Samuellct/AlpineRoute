// appels API backend
import type {
  CalcInput, SSEMessage,
  RouteFeature, RouteResult, RouteSummary, RouteDetail, UserZone, ZoneCreatePayload, PlaceResult, DevLayer,
} from './types'
import { warningsOf } from './gpx'

// echec d'un appel : le serveur donne une phrase et un code, sinon une phrase selon le statut
export class ApiError extends Error {}

const STATUS_TEXT: Record<number, string> = {
  404: 'Introuvable sur le serveur.',
  413: 'Demande trop volumineuse.',
  422: 'Saisie refusée par le serveur.',
  429: 'Serveur occupé, réessayer dans une minute.',
}
const FALLBACK_TEXTS = {
  unreachable: 'Serveur injoignable. Vérifier qu\'il est lancé, puis réessayer.',
  server: 'Erreur du serveur. Réessayer plus tard.',
  lost: 'Calcul perdu, le serveur a redémarré. Relancer le calcul.',
}

async function failure(resp: Response): Promise<ApiError> {
  const body = await resp.json().catch(() => null)
  // detail n'est une phrase que si elle vient de nous (liste d'objets chez fastapi, html chez nginx)
  if (typeof body?.detail === 'string' && body.code) return new ApiError(body.detail)
  if (resp.status in STATUS_TEXT) return new ApiError(STATUS_TEXT[resp.status])
  return new ApiError([502, 503, 504].includes(resp.status) ? FALLBACK_TEXTS.unreachable : FALLBACK_TEXTS.server)
}

export function errorText(e: unknown): string {
  return e instanceof ApiError ? e.message : FALLBACK_TEXTS.unreachable
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  const resp = await fetch(`/api/v1${path}`, init)
  if (!resp.ok) throw await failure(resp)
  return resp
}

const post = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
})

// lance le calcul async
export async function calculateRouteAsync({ start, end, params, profile }: CalcInput, signal: AbortSignal): Promise<string> {
  const resp = await request('/jobs', post({
    start_lat: start.lat, start_lon: start.lng, end_lat: end.lat, end_lon: end.lng, ...params, profile,
  }, signal))
  return (await resp.json()).job_id
}

// un calcul abandonne rend sa place aux suivants
export function cancelJob(jobId: string): void {
  request(`/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' }).catch(() => {})
}

const RETRY_MS = 3000
const RETRY_MAX = 10

// suivi SSE. Une coupure ne perd rien : le serveur garde le calcul et renvoie son etat a la reconnexion
export function subscribeProgress(
  jobId: string,
  onMessage: (msg: SSEMessage) => void,
  onError: (err: string) => void,
): () => void {
  let es: EventSource
  let timer: ReturnType<typeof setTimeout> | undefined
  let tries = 0

  const connect = () => {
    es = new EventSource(`/api/v1/jobs/${encodeURIComponent(jobId)}/events`)
    es.onmessage = ev => {
      let msg: SSEMessage
      try {
        msg = JSON.parse(ev.data)
      } catch {
        console.warn('SSE parse error', ev.data)
        return
      }
      tries = 0
      if (['completed', 'error', 'cancelled'].includes(msg.status)) es.close()
      onMessage(msg)
    }
    es.addEventListener('error', ev => {
      // avec des donnees, c'est le serveur qui parle : calcul inconnu
      if ((ev as MessageEvent).data) {
        es.close()
        onError(FALLBACK_TEXTS.lost)
        return
      }
      // CONNECTING : le navigateur se reconnecte seul. CLOSED : il a renonce, on reessaie un moment
      if (es.readyState !== EventSource.CLOSED) return
      if (++tries > RETRY_MAX) onError(FALLBACK_TEXTS.unreachable)
      else timer = setTimeout(connect, RETRY_MS)
    })
  }
  connect()

  return () => {
    clearTimeout(timer)
    es.close()
  }
}


// fichier GPX d'un itineraire affiche, enregistre ou non : le serveur l'ecrit
export async function exportGPX(result: RouteResult, route: RouteFeature, name: string, stale: boolean): Promise<Blob> {
  // ceux d'un autre trace restent dehors
  const resp = await request('/export/gpx', post({ route, name, stale, warnings: warningsOf(result, route) }))
  return resp.blob()
}


// =====================================================
//  Routes CRUD
// =====================================================

export async function fetchRouteHistory(
  limit = 50, offset = 0,
): Promise<RouteSummary[]> {
  const resp = await request(`/routes?limit=${limit}&offset=${offset}`)
  const data = await resp.json()
  return data.routes
}

export async function fetchRouteDetail(id: number): Promise<RouteDetail> {
  const resp = await request(`/routes/${id}`)
  return resp.json()
}

export async function deleteRoute(id: number): Promise<void> {
  await request(`/routes/${id}`, { method: 'DELETE' })
}


// =====================================================
//  Zones CRUD
// =====================================================

export async function fetchZones(): Promise<UserZone[]> {
  const resp = await request('/zones')
  const data = await resp.json()
  return data.zones
}

export async function createZone(payload: ZoneCreatePayload): Promise<{ id: number }> {
  const resp = await request('/zones', post(payload))
  return resp.json()
}

export async function deleteZone(id: number): Promise<void> {
  await request(`/zones/${id}`, { method: 'DELETE' })
}


// =====================================================
//  Alpine routes + segments
// =====================================================

export async function fetchAlpineRoutesGeoJSON(
  massif?: string,
): Promise<GeoJSON.FeatureCollection> {
  const params = massif ? `?massif=${encodeURIComponent(massif)}` : ''
  const resp = await request(`/alpine-routes/geojson${params}`)
  return resp.json()
}

export async function fetchSegmentsGeoJSON(
  segmentType?: string,
): Promise<GeoJSON.FeatureCollection> {
  const params = segmentType ? `?segment_type=${encodeURIComponent(segmentType)}` : ''
  const resp = await request(`/terrain-segments/geojson${params}`)
  return resp.json()
}


// =====================================================
//  Overlays (glaciers, cost surface)
// =====================================================

export async function fetchGlaciers(bbox: string): Promise<GeoJSON.FeatureCollection> {
  const resp = await request(`/glaciers?bbox=${bbox}`)
  return resp.json()
}

export interface CostSurfaceData {
  imageUrl: string
  bounds: [[number, number], [number, number]]  // [[sw_lng, sw_lat], [ne_lng, ne_lat]]
}

// calques dev du calcul (cout, altitude), rattaches au job
export async function fetchJobLayer(jobId: string, kind: DevLayer): Promise<CostSurfaceData> {
  const resp = await request(`/jobs/${encodeURIComponent(jobId)}/layers/${kind}`)

  const south = parseFloat(resp.headers.get('X-Bounds-South') || '0')
  const north = parseFloat(resp.headers.get('X-Bounds-North') || '0')
  const west = parseFloat(resp.headers.get('X-Bounds-West') || '0')
  const east = parseFloat(resp.headers.get('X-Bounds-East') || '0')

  const blob = await resp.blob()
  const imageUrl = URL.createObjectURL(blob)

  return {
    imageUrl,
    bounds: [[west, south], [east, north]],
  }
}

// recherche de lieu, passe par le backend (UA du projet, 1 req/s)
export async function searchPlace(q: string): Promise<PlaceResult[]> {
  const resp = await request(`/geocode?q=${encodeURIComponent(q)}`)
  const data = await resp.json()
  return data.results
}
