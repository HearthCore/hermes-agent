import { describe, expect, it } from 'vitest'

import { isLiveEngineMode, isPluginLiveMode, parseVoiceLiveStatus } from './voice-live'
import { engineShortName } from './voice-live-copy'

const vox = {
  available: true,
  label: 'VOX Realtime',
  transport: 'gpt-live-webrtc',
  voice: 'nova',
  voice_key: 'plugins.entries.vox.settings.live_voice',
  voices: [{ id: 'nova', name: 'Nova' }, { id: 7 }]
}

describe('plugin live engines', () => {
  it('accepts plugin modes and rejects malformed ones', () => {
    expect(isPluginLiveMode('plugin:vox')).toBe(true)
    expect(isLiveEngineMode('plugin:vox')).toBe(true)
    expect(isPluginLiveMode('plugin:')).toBe(false)
    expect(isPluginLiveMode('plugin:../x')).toBe(false)
  })

  it('parses a plugin engine and keeps only well-formed voices', () => {
    const status = parseVoiceLiveStatus({
      available: false,
      engines: { 'plugin:vox': vox },
      mode: 'plugin:vox',
      selected: 'plugin:vox'
    })

    expect(status?.available).toBe(true)
    expect(status?.engines['plugin:vox']).toMatchObject({
      label: 'VOX Realtime',
      voiceKey: 'plugins.entries.vox.settings.live_voice',
      voices: [{ id: 'nova', name: 'Nova' }]
    })
  })

  it('leaves a plugin on an unknown transport unavailable', () => {
    const status = parseVoiceLiveStatus({
      available: true,
      engines: { 'plugin:vox': { ...vox, transport: 'gateway-audio' } },
      mode: 'plugin:vox',
      selected: 'plugin:vox'
    })

    expect(status?.available).toBe(false)
    expect(status?.engines['plugin:vox']?.available).toBe(false)
  })

  it('names a plugin engine after its plugin', () => {
    expect(engineShortName({} as never, 'plugin:local-live')).toBe('Local Live')
  })

  it('prefers the name the engine gave itself', () => {
    parseVoiceLiveStatus({ available: false, engines: { 'plugin:vox': vox }, mode: 'chained', selected: 'chained' })

    expect(engineShortName({} as never, 'plugin:vox')).toBe('VOX Realtime')
  })
})
