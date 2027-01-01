// gestes qui touchent plusieurs parts de l'etat : chacune recoit sa propre mise a jour
import { cancelJob, createZone, errorText, followJob, jobFailure, startJob } from '../api'
import { useEffect } from 'react'
import type { Activity, HikerProfile, ZoneCreate } from '../types'
import { useCalc, useDisplay, useRequest } from './context'
import { flushDeletions } from './deletions'
import { giveConsent, hasConsent, loadProfile, parseProfile, profileFor, saveProfile } from './profile'
import { reloadZones, useZones } from './queries'
import { calcInput, emptyRequest, forgetParams, isStale, settingsOf, type RouteRequest } from './request'

export function useActions() {
  const [request, setRequest] = useRequest()
  const [{ result }, dispatchCalc] = useCalc()
  const [display, setDisplay] = useDisplay()
  const { data: zones } = useZones()

  const start = (r: RouteRequest, now = zones) => {
    const input = calcInput(r)
    if (!input) return
    setDisplay({ panel: null })
    dispatchCalc({ type: 'start', input, settings: settingsOf(r, now) })
  }
  // pas de niveau ou pas d'accord : on demande, le calcul part a la validation
  const ready = () => {
    if (request.profile && hasConsent()) return true
    setDisplay({ panel: null, dialog: { activity: request.activity, thenCalc: true } })
    return false
  }

  return {
    calculate: () => { if (ready()) start(request) },

    // chaque passage ecarte devient une zone interdite, gardee dans les zones a eviter
    avoidAndCalculate: async (avoided: ZoneCreate[]) => {
      if (!ready()) return
      for (const z of avoided) await createZone(z)
      start(request, avoided.length ? await reloadZones() : undefined)
    },

    chooseActivity: (activity: Activity) => {
      if (activity === request.activity) return
      const profile = profileFor(activity)
      // premier passage en alpinisme : son niveau d'abord
      if (!profile) return setDisplay({ panel: null, dialog: { activity, thenCalc: false } })
      saveProfile(profile)
      setRequest({ activity, profile })
    },

    changeProfile: (next: HikerProfile) => {
      const profile = parseProfile(next)!
      saveProfile(profile)
      setRequest({ activity: profile.activity, profile })
    },

    openSettings: () => {
      if (request.profile) setDisplay({ panel: display.panel === 'settings' ? null : 'settings' })
      else setDisplay({ panel: null, dialog: { activity: request.activity, thenCalc: false } })
    },

    confirmProfile: (profile: HikerProfile) => {
      saveProfile(profile)
      giveConsent()
      setRequest({ activity: profile.activity, profile })
      setDisplay({ dialog: null })
      if (display.dialog?.thenCalc) start({ ...request, activity: profile.activity, profile })
    },

    edit: () => setDisplay({ editing: result, passage: null, panel: null }),

    reset: () => {
      forgetParams()
      setRequest(emptyRequest(loadProfile()))
      dispatchCalc({ type: 'clear' })
      setDisplay({ dialog: null, panel: null, placing: null, drawing: false, drawnZone: null })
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
