import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { api } from '../services/api'
import type { CompanyProfile } from '../types'

interface ProfileContextValue {
  profiles: CompanyProfile[]
  activeProfile: CompanyProfile | null
  activeProfileId: number | null
  loadingProfiles: boolean
  selectProfile: (id: number) => void
  refreshProfiles: (selectId?: number) => Promise<void>
  profileVersion: number
}

const ProfileContext = createContext<ProfileContextValue>({
  profiles: [],
  activeProfile: null,
  activeProfileId: null,
  loadingProfiles: true,
  selectProfile: () => {},
  refreshProfiles: async () => {},
  profileVersion: 0,
})

export function ProfileProvider({ children }: { children: ReactNode }) {
  const [profiles, setProfiles] = useState<CompanyProfile[]>([])
  const [activeProfileId, setActiveProfileId] = useState<number | null>(() => {
    const saved = localStorage.getItem('cg-profile-id')
    return saved && /^\d+$/.test(saved) ? Number(saved) : null
  })
  const [loadingProfiles, setLoadingProfiles] = useState(true)
  const [profileVersion, setProfileVersion] = useState(0)

  const refreshProfiles = async (selectId?: number) => {
    const list = await api.getProfiles()
    setProfiles(list)
    let nextId = selectId ?? activeProfileId
    if (!nextId || !list.some((p) => p.id === nextId)) {
      nextId = list[0]?.id ?? null
    }
    setActiveProfileId(nextId)
    if (nextId !== null) {
      api.setActiveProfileId(nextId)
      localStorage.setItem('cg-profile-id', String(nextId))
    }
    setProfileVersion((v) => v + 1)
  }

  useEffect(() => {
    refreshProfiles()
      .catch(() => {})
      .finally(() => setLoadingProfiles(false))
  }, [])

  const selectProfile = (id: number) => {
    setActiveProfileId(id)
    api.setActiveProfileId(id)
    localStorage.setItem('cg-profile-id', String(id))
    setProfileVersion((v) => v + 1)
  }

  const activeProfile = profiles.find((p) => p.id === activeProfileId) ?? profiles[0] ?? null

  return (
    <ProfileContext.Provider
      value={{
        profiles,
        activeProfile,
        activeProfileId,
        loadingProfiles,
        selectProfile,
        refreshProfiles,
        profileVersion,
      }}
    >
      {children}
    </ProfileContext.Provider>
  )
}

export function useProfile() {
  return useContext(ProfileContext)
}
