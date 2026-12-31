// appels au serveur. Types et controles viennent du contrat (docs/openapi.json, npm run gen:api)
import createClient from 'openapi-fetch'
import type { paths } from './schema'
import { problem, type Checked, type Schemas } from './check'
import { ApiError, codeText, failure } from './errors'
import { warningsOf } from '../warnings'
import { t } from '../i18n'
import type { CalcInput, DevLayer, FeatureCollection, JobState, RouteFeature, ShownResult, ZoneCreate } from '../types'

export { errorText } from './errors'

const client = createClient<paths>({ baseUrl: '/api' })

interface Answer { data?: unknown; error?: unknown; response: Response }

async function send<A extends Answer>(call: Promise<A>): Promise<A> {
  let answer: A
  try {
    answer = await call
  } catch (e) {
    // 200 mais pas du json (page d'un proxy)
    if (e instanceof SyntaxError) throw unreadable(e)
    throw e
  }
  if (!answer.response.ok) throw failure(answer.response.status, answer.error)
  return answer
}

function unreadable(why: unknown) {
  console.warn('reponse hors contrat', why)
  return new ApiError('unreadable', t('errors.unreadable'))
}

function checked<N extends Checked>(data: unknown, name: N): Schemas[N] {
  const why = problem(name, data)
  if (why) throw unreadable(why)
  return data as Schemas[N]
}

async function read<N extends Checked>(call: Promise<Answer>, name: N): Promise<Schemas[N]> {
  return checked((await send(call)).data, name)
}

// ---- calcul ----

export async function startJob({ start, end, params, profile }: CalcInput, signal: AbortSignal): Promise<string> {
  const job = await read(client.POST('/v1/jobs', {
    body: { start_lat: start.lat, start_lon: start.lng, end_lat: end.lat, end_lon: end.lng, ...params, profile }, signal,
  }), 'JobCreated')
  return job.job_id
}

// un calcul abandonne rend sa place aux suivants
export function cancelJob(jobId: string): void {
  client.DELETE('/v1/jobs/{job_id}', { params: { path: { job_id: jobId } } }).catch(() => {})
}

const RETRY_MS = 3000
const RETRY_MAX = 10
const FINISHED = ['completed', 'error', 'cancelled']

// suivi SSE. Une coupure ne perd rien : le serveur garde le calcul et renvoie son etat a la reconnexion
export function followJob(jobId: string, onMessage: (msg: JobState) => void, onError: (text: string) => void): () => void {
  let es: EventSource
  let timer: ReturnType<typeof setTimeout> | undefined
  let tries = 0

  const connect = () => {
    es = new EventSource(`/api/v1/jobs/${encodeURIComponent(jobId)}/events`)
    es.onmessage = ev => {
      let msg: JobState
      try {
        msg = checked(JSON.parse(ev.data), 'JobState')
      } catch (e) {
        es.close()
        onError((e instanceof ApiError ? e : unreadable(e)).message)
        return
      }
      tries = 0
      if (FINISHED.includes(msg.status)) es.close()
      onMessage(msg)
    }
    es.addEventListener('error', ev => {
      // avec des donnees, c'est le serveur qui parle : calcul inconnu
      if ((ev as MessageEvent).data) {
        es.close()
        onError(codeText('job_not_found'))
        return
      }
      // CONNECTING : le navigateur se reconnecte seul. CLOSED : il a renonce, on reessaie un moment
      if (es.readyState !== EventSource.CLOSED) return
      if (++tries > RETRY_MAX) onError(codeText('unreachable'))
      else timer = setTimeout(connect, RETRY_MS)
    })
  }
  connect()

  return () => {
    clearTimeout(timer)
    es.close()
  }
}

// texte d'un calcul qui n'a pas abouti
export const jobFailure = (msg: JobState): string =>
  codeText(msg.status === 'cancelled' ? 'cancelled' : msg.code ?? undefined, msg.message)

// fichier GPX d'un itineraire affiche, enregistre ou non : le serveur l'ecrit
export async function exportGPX(result: ShownResult, route: RouteFeature, name: string, stale: boolean): Promise<Blob> {
  const { data } = await send(client.POST('/v1/export/gpx', {
    // les avertissements d'un autre trace restent dehors
    body: { route, name, stale, warnings: warningsOf(result, route) }, parseAs: 'blob',
  }))
  return data as unknown as Blob
}

// calques dev du calcul (cout, altitude), rattaches au job
export interface JobLayer {
  imageUrl: string
  bounds: [[number, number], [number, number]]  // [[ouest, sud], [est, nord]]
}

export async function fetchJobLayer(jobId: string, kind: DevLayer): Promise<JobLayer> {
  const { data, response } = await send(client.GET('/v1/jobs/{job_id}/layers/{kind}', {
    params: { path: { job_id: jobId, kind } }, parseAs: 'blob',
  }))
  const [west, south, east, north] = ['West', 'South', 'East', 'North'].map(side => Number(response.headers.get(`X-Bounds-${side}`)))
  return { imageUrl: URL.createObjectURL(data as unknown as Blob), bounds: [[west, south], [east, north]] }
}

// ---- historique ----

export const fetchRoutes = async () =>
  (await read(client.GET('/v1/routes', { params: { query: { limit: 50 } } }), 'RouteList')).routes

export const fetchRoute = (id: number) =>
  read(client.GET('/v1/routes/{route_id}', { params: { path: { route_id: id } } }), 'RouteDetail')

export async function deleteRoute(id: number): Promise<void> {
  await send(client.DELETE('/v1/routes/{route_id}', { params: { path: { route_id: id } }, keepalive: true }))
}

// ---- zones ----

export const fetchZones = async () => (await read(client.GET('/v1/zones'), 'ZoneList')).zones

export const createZone = async (body: ZoneCreate) => (await read(client.POST('/v1/zones', { body }), 'Done')).id

export async function deleteZone(id: number): Promise<void> {
  await send(client.DELETE('/v1/zones/{zone_id}', { params: { path: { zone_id: id } }, keepalive: true }))
}

// ---- calques et lieux ----

const features = async (call: Promise<Answer>) => (await read(call, 'FeatureCollection')) as unknown as FeatureCollection

export const fetchTraces = () => features(client.GET('/v1/alpine-routes/geojson'))
export const fetchSegments = () => features(client.GET('/v1/terrain-segments/geojson'))
export const fetchGlaciers = (bbox: string) => features(client.GET('/v1/glaciers', { params: { query: { bbox } } }))

// fond et relief prepares sur le serveur
export const fetchMapFiles = () => read(client.GET('/v1/map'), 'MapFiles')

// passe par le serveur (UA du projet, 1 req/s)
export const searchPlace = async (q: string) =>
  (await read(client.GET('/v1/geocode', { params: { query: { q } } }), 'PlaceList')).results
