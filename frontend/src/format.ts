// nombres a la francaise
export const formatKm = (km: number): string => `${km.toFixed(1).replace('.', ',')} km`
export const formatMeters = (m: number): string => m < 1000 ? `${Math.round(m)} m` : formatKm(m / 1000)
// 2026-12-23 -> 23/12/2026
export const formatDate = (iso: string): string => iso.slice(0, 10).split('-').reverse().join('/')
