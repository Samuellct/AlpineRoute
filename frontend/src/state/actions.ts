// gestes qui touchent plusieurs parts de l'etat : chacune recoit sa propre mise a jour
import { cancelJob, errorText, fetchRoute, followJob, jobFailure, startJob } from '../api'
import { useEffect } from 'react'
import type { Activity, HikerProfile } from '../types'
import { useCalc, useDisplay, useRequest } from './context'
import { flushDeletions } from './deletions'
import { loadProfile, profileFor, saveProfile } from './profile'
import { useZones } from './queries'
import { calcInput, emptyRequest, isStale, requestOf, settingsOf, type RouteRequest } from './request'

export function useActions() {
  const [request, setRequest] = useRequest()
  const [, dispatchCalc] = useCalc()
  const [display, setDisplay] = useDisplay()
  const { data: zones } = useZones()

  const start = (r: RouteRequest) => {
    const input = calcInput(r)
    if (input) dispatchCalc({ type: 'start', input, settings: settingsOf(r, zones) })
  }

  return {
    // pas de profil : on le demande, le calcul part a la validation
    calculate: () => {
      if (request.profile) start(request)
      else setDisplay({ dialog: { activity: request.activity, thenCalc: true } })
    },

    chooseActivity: (activity: Activity) => {
      const profile = profileFor(activity)
      if (!profile) return setDisplay({ dialog: { activity, thenCalc: false } })
      saveProfile(profile)
      setRequest({ activity, profile })
    },

    confirmProfile: (profile: HikerProfile) => {
      saveProfile(profile)
      setRequest({ activity: profile.activity, profile })
      setDisplay({ dialog: null })
      if (display.dialog?.thenCalc) start({ ...request, activity: profile.activity, profile })
    },

    // le profil du navigateur n'est pas remplace : seule la demande en cours prend celui de l'itineraire
    openRoute: async (id: number) => {
      const detail = await fetchRoute(id)
      const next = requestOf(detail, request)
      setRequest(next)
      dispatchCalc({
        type: 'show', settings: settingsOf(next, zones),
        result: {
          status: 'ok', route: detail.geojson, computation_time_s: detail.computation_time_s ?? 0,
          strategy: detail.geojson?.properties.strategy ?? undefined, warnings: detail.warnings,
        },
      })
      setDisplay({ tab: 'calcul' })
    },

    reset: () => {
      setRequest(emptyRequest(loadProfile()))
      dispatchCalc({ type: 'clear' })
      setDisplay({ dialog: null, drawing: false, drawnZone: null })
    },
  }
}

// un reglage a bouge depuis le resultat affiche
export function useStale(): boolean {
  const [request] = useRequest()
  const [calc] = useCalc()
  const { data: zones } = useZones()
  return calc.result !== null && isStale(calc.settings, settingsOf(request, zones))
}

// suivi du calcul demande : monte au-dessus des onglets
export function useCalculation() {
  const [{ id, input, status }, dispatch] = useCalc()
  const running = status === 'running'

  useEffect(() => {
    if (!running || !input) return
    const abort = new AbortController()
    let unsubscribe = () => {}
    let pending: string | null = null // calcul que le serveur fait encore
    const failed = (error: string) => dispatch({ type: 'failed', id, error })
    const start = async () => {
      try {
        await flushDeletions()
        if (abort.signal.aborted) return
        const jobId = await startJob(input, abort.signal)
        pending = jobId
        unsubscribe = followJob(jobId, msg => {
          if (['completed', 'error', 'cancelled'].includes(msg.status)) pending = null
          if (msg.status === 'completed' && msg.result) dispatch({ type: 'done', id, result: msg.result })
          else if (msg.status === 'error' || msg.status === 'cancelled') failed(jobFailure(msg))
          else dispatch({ type: 'progress', id, progress: msg.progress, step: msg.step })
        }, failed)
      } catch (e) {
        if (!abort.signal.aborted) failed(errorText(e))
      }
    }
    // au tour suivant : le double montage de StrictMode n'envoie pas deux calculs
    const timer = setTimeout(start, 0)
    return () => {
      clearTimeout(timer)
      abort.abort()
      unsubscribe()
      if (pending) cancelJob(pending)
    }
  }, [running, id, input, dispatch])
}
