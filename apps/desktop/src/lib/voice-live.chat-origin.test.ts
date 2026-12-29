// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { VoiceLiveSession } from './voice-live'

// A plugin engine that reports back after the call needs the chat it was started from. It is named
// when the session is created, and only to a plugin: the vendor request body stays as it was.

function install() {
  const PeerConnection = class {
    addEventListener = () => undefined
    addTrack = () => undefined
    close = () => undefined
    connectionState = 'new'
    createDataChannel = () => ({ addEventListener: () => undefined, close: () => undefined, send: () => undefined })
    createOffer = async () => ({})
    iceGatheringState = 'complete'
    localDescription = { sdp: 'v=0\r\n' }
    setLocalDescription = async () => undefined
    setRemoteDescription = async () => undefined
  }

  const track = { enabled: true, stop: vi.fn() }
  Object.defineProperty(globalThis, 'RTCPeerConnection', { configurable: true, value: PeerConnection })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: vi.fn(async () => ({ getAudioTracks: () => [track], getTracks: () => [track] })) }
  })
  const api = vi.fn(async (_request: { body?: unknown }) => ({
    ok: true,
    session: { id: 'live_1' },
    transport: { sdp: 'answer', type: 'answer' }
  }))
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return async (engine: 'gpt-live' | 'plugin:vox', chat: null | string) => {
    const session = new VoiceLiveSession(
      {
        chatSessionId: () => chat,
        onClosed: () => undefined,
        onDelegation: () => undefined,
        onError: () => undefined
      },
      null,
      engine
    )
    await session.start([])
    session.close()

    return api.mock.calls[0]?.[0].body
  }
}

afterEach(() => {
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

describe('the chat a live call was started from', () => {
  it('is named to a plugin engine', async () => {
    expect(await install()('plugin:vox', 'chat-1')).toMatchObject({ chat_session_id: 'chat-1' })
  })

  it('is left out for a chat that does not exist yet', async () => {
    expect(await install()('plugin:vox', null)).not.toHaveProperty('chat_session_id')
  })

  it('is never part of a vendor engine request', async () => {
    expect(await install()('gpt-live', 'chat-1')).not.toHaveProperty('chat_session_id')
  })
})
