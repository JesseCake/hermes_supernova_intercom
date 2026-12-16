# Supernova intercom for Hermes

Smart speakers and phone lines for [Hermes Agent](https://github.com/NousResearch/hermes-agent):
wake a speaker or pick up the phone, talk, and Hermes answers out loud. It knows who is speaking, can
announce things unprompted (or ring you), and hangs up when the conversation is done.

## Where this comes from

[Supernova](https://github.com/JesseCake/supernova) was a home-grown voice assistant: a server
on a Jetson plus small speakers around the house, built to be a friendly presence for the household
rather than a gadget. It had its own agent loop, tools and memory. [Hermes Agent](https://github.com/NousResearch/hermes-agent)
now does the agent part far better than one person's project could, so rather than keep building a
parallel framework, the parts that made Supernova a household companion are being ported to Hermes
as plugins:

- **this plugin**: Supernova's speakers and phone line, turn-taking and voice ID, as a Hermes platform;
- **[supernova-memory](https://github.com/JesseCake/hermes_supernova_memory)**: Supernova's
  per-person memory, recalled by meaning, as a Hermes memory provider.

The speakers speak the same protocol as before, so existing Supernova speakers work unchanged.

## Speakers

Any of these speaker endpoints can connect to the plugin:

| Endpoint | Hardware |
| --- | --- |
| [supernova_satellite_linux](https://github.com/JesseCake/supernova_satellite_linux) | Raspberry Pi or any Linux box with a microphone and speaker; wake word |
| [supernova-satellite-m5atomecho](https://github.com/JesseCake/supernova-satellite-m5atomecho) | M5Stack Atom Echo; press the button to talk |
| [supernova-kincony-idf](https://github.com/JesseCake/supernova-kincony-idf) | KinCony board, ESP-IDF firmware |

Point each one's voice server setting at the machine running Hermes, port **10400**. Each speaker
sends a unique id when it connects (`kitchen`, `lounge`, ...); that id is how Hermes knows it.

## Phone lines

Phones on an [Asterisk](https://www.asterisk.org/) server (an analogue phone on an ATA such as the
Grandstream HT802, a desk phone, a softphone) are endpoints too. Dial the agent's extension and it
answers; a cron job or `send_message` to the line rings the phone and speaks when you pick up. A
phone line is a chat just like a speaker, with the same conversations, interrupting, hang-ups and
voice ID, minus the beeps. See [Phone lines](#phone-lines-asterisk) below to set one up.

Speakers and phone lines can each be switched off: phones only (no speaker port open), speakers
only, or both.

## What you get

| | |
| --- | --- |
| **Conversations** | Wake word or button → "I'm here" → talk. Each wake is a fresh Hermes conversation. |
| **Natural turn-taking** | Silence detection ends your turn; the answer is spoken sentence by sentence as the model writes it. Talk over it to interrupt. |
| **Hanging up** | The agent ends the call itself (`end_conversation` tool) once you're done, or say "finish conversation", press the button, or stay quiet for 30 s. |
| **Never silent for long** | A short cue while a tool runs ("Searching.", "Checking my notes."), "Just a moment" if the first words are slow, "Still working on it" on long jobs. |
| **Announcements** | Anything Hermes sends to a speaker outside a conversation (a cron job, a reminder, a message from another agent) is spoken; reply and the conversation carries on. |
| **Fast speech-to-text** | NVIDIA Parakeet on the CPU: about 0.1 s for a spoken command, where Whisper takes about 1 s. A list of names and words (people, pets, streets) it listens for. Whisper is one setting away. |
| **Always knows the time** | Each message is stamped with when it was said (`[Sunday 13 December 2026, 12:38 pm AEDT]`), so the time is answered straight away, without a tool call. |
| **Voice ID** | Recognises who is talking, so the agent knows it's Jesse and not Dean. Enrol through the speakers in 20 seconds. |
| **Fast on a Jetson** | With [hermes_llama_cache](https://github.com/JesseCake/hermes_llama_cache), each wake loads the saved prompt start instead of reprocessing 13-30K tokens. |

## Install

You need Hermes with a local or remote LLM, and preferably a separate Hermes **profile** (agent) for
voice, so the speakers get their own model slot, history and settings. Hermes creates a command for
each profile: `voice` below is the same as `hermes -p voice`.

```bash
hermes profile create voice
git clone https://github.com/JesseCake/hermes_supernova_intercom ~/hermes_supernova_intercom
mkdir -p ~/.hermes/profiles/voice/plugins
ln -s ~/hermes_supernova_intercom ~/.hermes/profiles/voice/plugins/supernova_intercom
voice plugins enable supernova-intercom     # installs the Python dependencies into Hermes
voice intercom setup                         # voice, speakers, slots... (see below)
voice model                                   # the model the speakers talk to
hermes gateway migrate                        # if your main agent already runs a gateway (see below)
hermes gateway restart
```

- Link the repository folder itself (the one holding `plugin.yaml`), with an absolute path or `~`:
  a relative link is resolved from inside `plugins/` and breaks.
- Nothing is installed by hand. Hermes installs `numpy`, `onnxruntime` and `sherpa-onnx` from
  `pyproject.toml` into its own environment. The voice ID model (30 MB, checksum-verified) and the
  Silero VAD model download themselves on first start; a Jetson that ran Supernova reuses its copy.
- Piper (the text-to-speech engine) is installed once through `voice tools` → Voice & TTS → Piper.

**One gateway for every agent.** Hermes runs one gateway process that serves all profiles. If your
main agent already has one, `hermes gateway migrate` (try `--dry-run` first) folds the voice agent
into it. The speaker listener still binds its own port, and voice conversations use the voice
agent's model, settings and history.

**Updating:**

```bash
cd ~/hermes_supernova_intercom && git pull
hermes gateway restart
```

## Configuration

### `voice intercom setup`

Asks for each choice, with a default you accept by pressing Enter:

```
Piper voice for the speakers:
  1) /home/you/.hermes/profiles/voice/piper-voices/myvoice.onnx
  2) keep current
  or type a path to an .onnx file
Choice [1]:
Which speakers may talk to it? Enter = every speaker on the LAN, or list ids (e.g. kitchen,lounge):
Turn thinking off for fast replies? (Y/n):
Speech-to-text: parakeet (fast, about 0.1 s) or whisper (about 1 s) [parakeet]:
Names and words to listen for, comma separated (people, pets, streets; Enter = keep) []: Dean, Chudney
Whisper model (the whisper engine, and Parakeet's fallback) [base.en]:
Listen port [10400]:
llama-server slot for voice at http://jetson.lan:8080/v1 (n = don't pin) [1]:
Slot for your main agent, so it never uses the voice slot (n = leave it) [0]:
Slot for this agent's background calls (memory lookups, reviews, titles) [0]:
Write these settings? (Y/n):
```

Voices are listed from the profile's `piper-voices/` (and `voices/`), the main Hermes home's, and
Piper's download cache. Options skip the matching question; `-y` asks nothing:

| Option | Default | What it does |
|---|---|---|
| `--voice PATH` | keep current | Piper voice: your `.onnx` (with its `.onnx.json` beside it), a Hugging Face repo, or a stock voice name |
| `--allow kitchen,lounge` | every speaker on the LAN | Only these speaker ids may talk |
| `--port N` | 10400 | Listen port |
| `--stt parakeet\|whisper` | `parakeet` | Speech-to-text engine (see [Speech-to-text](#speech-to-text)) |
| `--words "Dean,Chudney"` | keep current | Names and words for speech-to-text to listen for |
| `--whisper-model NAME` | `base.en` | faster-whisper model: the whisper engine, and Parakeet's fallback |
| `--keep-thinking` | thinking off | Leave the model's reasoning setting alone |
| `--slot N` | 1 | llama-server slot for voice conversations |
| `--main-slot N` | 0 | llama-server slot for the main agent (written to `~/.hermes/config.yaml`) |
| `--aux-slot N` | main slot, or 0 | slot for the voice agent's background calls; must differ from `--slot` |
| `--no-slot` | | Don't pin slots |
| `--no-cuda` | CUDA on | Run Piper on the CPU |
| `-y` | | Ask nothing |

`voice intercom disable` turns the whole intercom off again (speakers and phone lines).

A Piper voice on Hugging Face can be given by its repo: the link copied from the site, `hf:owner/repo`,
or just `owner/repo`.

```bash
voice intercom setup --voice https://huggingface.co/campwill/HAL-9000-Piper-TTS
```

The voice and its `.onnx.json` are downloaded once into
`~/.cache/hermes-supernova-intercom/voices/`, pinned to the repo's current commit, and Piper is
pointed at that copy. A repo with several voices needs one named: `owner/repo/voice.onnx`. `@rev`
picks a branch, tag or commit: `owner/repo@v2`.

What it writes to the voice profile's `config.yaml` (you can also write this by hand):

```yaml
platforms:
  supernova_intercom:
    enabled: true
    extra:
      stt:
        engine: parakeet                # or whisper
        words: [Dean, Chudney]          # names and words to listen for
agent:
  reasoning_effort: none                # thinking off for fast first words
stt:
  provider: local                       # faster-whisper: the whisper engine, and Parakeet's fallback
  local:
    model: base.en
tts:
  provider: piper
  piper:
    voice: /home/you/voices/myvoice.onnx
    use_cuda: true
  streaming:
    provider: intercom_sentences       # speak each sentence as soon as it is written
tools:
  tool_search:
    enabled: "off"                      # offer end_conversation directly; one less round trip
privacy:
  redact_pii: true                      # keeps the per-wake id out of the system prompt
auxiliary:                              # with slots chosen: every background task...
  title_generation:
    model_upgrade_enabled: false        # (no separate title request)
    extra_body: {id_slot: 0}            # ...goes to the background slot
  # ...one entry per background task
providers:
  llama-server-slot:                    # only with a slot chosen
    base_url: http://jetson.lan:8080/v1 # same as model.base_url
    extra_body: {id_slot: 1, cache_prompt: true}
```

and in the profile's `.env`: `SUPERNOVA_INTERCOM_ALLOW_ALL_USERS=true` (every speaker), or
`SUPERNOVA_INTERCOM_ALLOWED_USERS=kitchen,lounge`.

### Listener settings

Every setting has a default. Override any of them under `platforms.supernova_intercom.extra`, or
with an environment variable `SUPERNOVA_INTERCOM_<KEY>`:

```yaml
platforms:
  supernova_intercom:
    enabled: true
    extra:
      greeting: "I'm here"
      silence_s: 0.7               # silence that ends your turn
      vad_threshold: 0.5           # speech detection sensitivity
      idle_timeout_s: 30           # hang up after this long with nobody talking
      slow_notice_s: 6             # "Just a moment" if the first words take longer
      keepalive_s: 40
      turn_timeout_s: 180          # give up on a turn that never finishes
      close_phrase: "finish conversation"
      allowed_networks: "127.0.0.0/8,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,::1/128,fc00::/7,fe80::/10"
      token: ""                    # if set, speakers must send it in their HELO (or SUPERNOVA_INTERCOM_TOKEN)
      speakers: true               # false: no speaker port (phone lines only)
      voice_barge_in: true         # talk over a reply to stop it; see "Barge-in" below
      barge_threshold: 0.8
      barge_min_s: 0.3
      tool_cues:                   # see "Tool cues" below
        web: "Let me look that up."
        memory: ""
```

`SUPERNOVA_INTERCOM_HOME_CHANNEL=kitchen` in `.env` picks the default speaker for announcements.

### Phone lines (Asterisk)

The plugin connects to Asterisk's REST interface (ARI) on the same machine or the network. When the
dialplan runs `Stasis(supernova)` for a call, the call is the plugin's: it answers, says "Hello.", and
the conversation goes exactly as it does on a speaker.

```bash
voice intercom phone setup     # ARI address, user and password, and your lines; then tests them
voice intercom phone test      # check the login and that each line's phone is registered
voice intercom phone off       # stop answering
voice intercom speakers off    # phone lines only: close the speaker port
```

What it writes (the ARI password goes to `.env` as `SUPERNOVA_PHONE_ARI_PASSWORD`):

```yaml
platforms:
  supernova_intercom:
    enabled: true
    extra:
      speakers: true                    # false for phone lines only
      phone:
        enabled: true
        ari: {url: "http://127.0.0.1:8088", user: supernova}
        lines:                          # id (the chat id): its extension and a name
          hall: {number: "100", name: "Hall phone"}
        # optional:
        app: supernova                  # the name in Stasis(...)
        greeting: "Hello."
        silence_s: 1.0                  # people pause longer on the phone
        echo_cancelling: true           # talking over a reply interrupts it
        speech_gain_db: -9              # the agent's voice on the line; 0 = as loud as Piper makes it
        answer_unknown: false           # answer numbers that aren't a line (as the first line)
        ring_timeout_s: 30              # an announcement nobody answers is dropped (and logged)
        transfer_digit: "0"             # press 0 to leave the agent for the dialplan ("" = off)
        transfer_to: "internal,transfer,1"
        rtp_host: 127.0.0.1             # this machine's address as Asterisk sees it
```

Asterisk's side needs root, so `phone setup` prints it rather than writing it:

```ini
; /etc/asterisk/http.conf
[general]
enabled = yes
bindaddr = 127.0.0.1
bindport = 8088

; /etc/asterisk/ari.conf
[general]
enabled = yes
[supernova]
type = user
read_only = no
password = something-long

; /etc/asterisk/extensions.conf, in the context your phones dial from
exten => 900,1,NoOp(Hermes)
 same => n,Answer()
 same => n,Stasis(supernova)
 same => n,Hangup()
```

How a call behaves:

- **Who's calling.** The caller ID picks the line (`hall` above). Calls from numbers that aren't a
  line are turned away unless `answer_unknown` is on. A second call while one is going gets busy.
- **Hanging up.** The agent's `end_conversation`, "finish conversation", 30 s of silence, or you
  hanging up. The agent's goodbye plays to the end first, and you can talk over it to carry on.
- **Interrupting.** Phones cancel their own line echo, so talking over the agent stops it, as on an
  echo-cancelling speaker (`echo_cancelling: false` if your line echoes and it stops itself).
- **Announcements.** `send_message` or a cron job to `supernova_intercom:hall` rings the phone. When
  someone answers they hear the announcement and can reply. If nobody answers in `ring_timeout_s`
  it's dropped, with a warning in the log.
- **Voice ID** works on calls, but phone audio is narrowband, so it's less sure than on a speaker:
  enrol through a speaker. Calls never pick up a pending `intercom enroll`.
- **The agent knows it's a phone call.** Each turn tells it which line it's on.

### Announcements

Anything Hermes delivers to a speaker outside a conversation is spoken:

```bash
voice cron create "0 7 * * *" "Give me a 2-sentence weather summary for today" \
  --deliver supernova_intercom:kitchen --no-wrap-response
```

If the speaker is mid-conversation, the announcement waits until it hangs up. The gateway must be
running, since the speakers are connected to it; a separate `hermes send` process can't reach them.

### Tool cues

While the agent uses a tool, the speaker says a short phrase instead of going quiet: "Searching.",
"Adding that.", "Checking the trains." Only the phrase is spoken, never the tool's output. Each
phrase is said at most once per question, never over the answer, and the audio is made once at
startup so it plays instantly. Cues only happen on the speakers.

The phrase for a tool comes from, first match wins:

1. **Your config**, `tool_cues` above, by tool name (`lists_add`) or toolset name (`web`).
   `""` silences one, `tool_cues: false` turns them all off.
2. **The tool's own plugin.** A plugin can carry its phrases as a plain table in its code. Only the
   speakers read it, so it changes nothing anywhere else:

   ```python
   SPOKEN_CUES = {"lists_add": "Adding that.", "lists_show": "Checking the list."}
   ```

   [Lists](https://github.com/JesseCake/hermes_named_lists),
   [recipes](https://github.com/JesseCake/hermes_recipes),
   [train times](https://github.com/JesseCake/hermes_ptv_melbourne) and
   [memory](https://github.com/JesseCake/hermes_supernova_memory) all do.
3. **Built-in phrases** for Hermes' own tools: "Searching." (web), "Reading that page.", "Checking
   online." (browser), "Checking my notes." (memory), "Setting that up." (scheduled jobs), "Having a
   look." (images), "Making that now." (image generation).
4. **"Working."** for anything else. Change it with `"*": "One moment."`, or `"*": ""` to keep
   unknown tools quiet. The hang-up, clarifying questions, the agent's planning notes and speech
   never get a cue.

### Voice ID

Enrol each person once, through a speaker, so it learns their voice through the same microphones
it will hear them on:

```bash
voice intercom enroll Jesse                # then wake any speaker within 2 minutes
voice intercom enroll Dean --speaker kitchen
voice intercom enroll Jesse --add          # add more voiceprints, e.g. through another speaker
voice intercom voices                      # who is enrolled
voice intercom forget Dean
```

The speaker says "Hi Jesse, let's learn your voice" and asks them to talk naturally for about 20
seconds; the command shows progress and reports when it's done. Nothing said during enrolment
reaches the agent, and no restart is needed.

From then on a recognised person's message reaches the agent as
`[Identified by voice: Jesse] what's on today?`. Someone who isn't recognised gets no tag; the agent then
doesn't know who it's talking to. Voice ID is for personalisation, not security: a recording or a
good impression can fool it, so don't let it unlock anything.

A conversation's first message also says where it is and how it started:
`[Via the Kitchen speaker]`, `[Phone call on the Office Desk line]`, or, when someone answers an
announcement, `[You announced on the speaker: "…"]`. These ride in the message, never the system prompt,
so every speaker, phone line and announcement shares one prompt start, and a prompt cache such as
[hermes_llama_cache](https://github.com/JesseCake/hermes_llama_cache) reuses it across all of them.

Tuning, under `platforms.supernova_intercom.extra.voice_id`:

```yaml
voice_id:
  enabled: true        # false turns voice ID off
  threshold: 0.35      # minimum score to accept anyone
  margin: 0.08         # how far ahead of the next person they must be
  enrol_seconds: 20    # speech needed to finish an enrolment
  model_path: ""       # use this .onnx instead of the downloaded model
```

The defaults come from `scripts/eval_voiceid.py` on two people recorded through three speakers:
97% of 0.8–3 s utterances identified, the rest left unknown, none given to the wrong person, and no
stranger accepted. To check them on your own voices, record a few `<name>_<n>.wav` files per person
(16 kHz mono, ideally through different speakers) and run
`python scripts/eval_voiceid.py ~/recordings --stranger someone_else.wav`.

### Speech-to-text

Two engines, chosen in `config.yaml` (or with `intercom setup --stt`):

```yaml
platforms:
  supernova_intercom:
    extra:
      stt:
        engine: parakeet        # parakeet (default) or whisper
        words:                  # names and words to listen for, used by either engine
          - Dean
          - Chudney
          - Flinders Street
        words_boost: 1.5        # Parakeet only: how hard to lean towards them (0-4)
        threads: 4              # Parakeet only: CPU threads
```

- **parakeet** (default): NVIDIA's Parakeet TDT 110M, run by sherpa-onnx (already installed for voice
  ID) on the CPU. It only processes what was said, where Whisper always processes a 30-second window,
  so a spoken command takes about 0.1 s instead of about 1 s. The model (about 110 MB) is downloaded by
  `intercom setup`, or on the first gateway start, into `~/.cache/hermes-supernova-intercom/`, and
  checked against pinned checksums. Until it's there, or if it ever fails, the speakers use Whisper.
- **whisper**: Hermes' own speech-to-text, with its `stt.local` settings (model, language and so on).

**The words list** is for names a general model doesn't know, or spells the common way: people, pets,
streets, stations. Parakeet leans towards them as it decodes; Whisper is given them as its prompt.
Add and remove words with:

```bash
voice intercom words                         # list them
voice intercom words add Chudney "Flinders Street"
voice intercom words remove Chudney
hermes gateway restart                        # apply
```

Keep the list to words that actually get misheard. `words_boost` above about 2 makes Parakeet hear
the words where they weren't said; 1.5 fixed "Chutney" → "Chudney" and "Dane" → "Dean" with no
side effects on our recordings.

**How they compare.** On 16 real recordings from our speakers (two people, three speakers), on a
Jetson Orin NX CPU:

| | Whisper base.en | Parakeet 110M |
|---|---|---|
| Short commands (1-6 s) | 0.9-1.3 s | 0.04-0.17 s |
| Longer speech (11-19 s) | 1.6-2.4 s | 0.3-0.6 s |
| Accuracy | | about the same; both slip on one-word mumbles |

Whisper also invented "Ta-da. Ta-da. Ta-da..." from 0.7 s of noise and took 18 s doing it; Parakeet
returned nothing.

### Keeping it fast

- **Context:** Hermes needs at least 64K context, so start llama-server with `-c 65536` or more.
  With `--parallel 2`, `-c` is split between slots, so double it.
- **Its own slot:** give voice its own llama-server slot (setup does this), so a long work session in
  another agent never evicts the voice prompt from the cache.
- **Fewer tools:** each tool lengthens the prompt. Trim the voice agent with `voice tools`.
- **Big tool results:** a tool that returns a lot (a smart-home dump of every entity) is processed
  like any prompt text, at a few hundred tokens a second. Expose less, or leave that tool out.

## How it works

### The connection

Each speaker keeps one TCP connection to the plugin. Every frame is a 4-byte tag, a little-endian
`uint32` length, and a payload; audio both ways is 16 kHz mono int16 PCM.

| Speaker → Hermes | | Hermes → speaker | |
| --- | --- | --- | --- |
| `HELO` | JSON: id, name, (token), (features) | `RDY0` | your turn: open the mic |
| `WAKE` / `OPEN` | wake word or button | `TTS0` | speech audio, in chunks |
| `MIC1` | microphone open | `THNK` | utterance received, thinking |
| `AUD0` | microphone audio | `BEEP` | a cue tone |
| `STOP` | done talking (push-to-talk released) | `CALL` | start a conversation (announcement) |
| `INT0` | barge-in | `CLOS` | conversation over |
| `BYE0` | hang up | `HUSH` | stop playing now (echo-cancelling speakers only) |

Connections are accepted only from `allowed_networks` (private ranges by default), then only from
speaker ids Hermes allows (`SUPERNOVA_INTERCOM_ALLOWED_USERS` or `..._ALLOW_ALL_USERS`). Each
speaker is a Hermes chat whose id is the speaker's id.

### A conversation

1. **Wake.** The speaker sends `WAKE`; the plugin opens a new Hermes conversation for it, says the
   greeting and sends `RDY0`.
2. **Listening.** The speaker opens its mic (`MIC1`) and streams audio, which goes through Silero
   VAD. After 0.7 s of silence (or `STOP` from a push-to-talk button) the utterance, plus 1 s of audio
   from before speech was detected, is complete, and the speaker is told `THNK`.
3. **Transcription and voice ID**, at the same time: Parakeet (or Hermes' Whisper) writes
   the text while the voice is compared with everyone enrolled.
4. **The turn.** The text, stamped with the time and tagged with the speaker's name if recognised,
   goes to Hermes like any chat message (see below). Hermes runs the agent with the voice profile's model, tools and memory.
5. **Speaking.** As the model writes, each finished sentence is synthesised (Piper) and streamed to
   the speaker as `TTS0`. Model reasoning is stripped from anything spoken. While a tool runs, a cue
   fills the silence. You can cut in (see "Barge-in" below): queued speech is dropped and the turn
   interrupted.
6. **Next turn or hang-up.** After the reply the speaker listens again. The agent ends the call with
   `end_conversation`, which closes the speaker (`CLOS`) after the last sentence. It can't hang up
   straight after asking a question. Small models don't always make the call, so the plugin also
   hangs up when:
   - the model writes the call or a stage direction as text instead (`<end_conversation>`,
     `[Call ended]`, `*hangs up*`), which is never spoken;
   - your message only closed the conversation ("thanks, that's all", "no that's okay, goodbye")
     and the reply doesn't ask you anything. "Thanks, and what about tomorrow?" doesn't count.

### Barge-in

Every speaker can interrupt a reply with a button or its own detection, by sending `INT0`.

A speaker with **echo cancellation** can also be interrupted just by talking over it. Its mic hears
the room rather than its own playback, so it's safe to keep listening while it talks. It says so
when it connects:

```json
{"id": "kitchen", "name": "Kitchen", "features": {"echo_cancelling": true}}
```

and then keeps streaming mic audio while it's thinking and speaking, from the greeting on. Once
it has started speaking (the greeting counts: some people start talking straight after the wake word),
the plugin listens to that audio with the same Silero VAD, but stricter: every 100 ms frame for
`barge_min_s` (0.3 s) must be at least `barge_threshold` (0.8) likely to be speech, so a cough, a
clatter or leftover echo doesn't count. When someone does talk over it:

1. the plugin sends `HUSH`, and the speaker stops playing and drops anything it already has;
2. the turn is cancelled in Hermes;
3. what the person is saying, from a second before they started, becomes the next utterance, so
   they don't have to repeat themselves. The speaker's `RDY0`/`MIC1` in between doesn't cut it off.
4. that message reaches the agent tagged `[Interrupted your reply to say:]` (a button `INT0` gets
   the same tag), and the voice prompt tells it what that means: they didn't hear the rest, so
   answer what they said now rather than carrying on. Talking over a goodbye cancels the hang-up:
   the plugin waits for the goodbye to finish playing before it closes.

`voice_barge_in` is `true` for every speaker that reports echo cancellation, `false` for none, or a
list of speaker ids (`"kitchen,lounge"`) to allow only those. Speakers that don't report it never
get `HUSH` and work as before.

### Phone calls

A phone line talks to the intercom server through the same frames a speaker sends over TCP, so all
of the above applies to calls unchanged. The plugin keeps a WebSocket open to Asterisk's ARI and
registers the lines while it's up. For each call it creates an `externalMedia` channel, bridges it to
the caller and streams the audio both ways over RTP on localhost:

| Call | Speaker protocol frame |
| --- | --- |
| Call answered (or our outbound call picked up) | `WAKE` (or `OPEN` with the announcement) |
| Caller's audio (RTP from Asterisk) | `AUD0`, all the time |
| `TTS0` / `HUSH` | played out as paced 20 ms RTP packets / dropped |
| Everything queued has played after `RDY0` | `MIC1` |
| `CLOS` | hang up, once the last words have played |
| `CALL` (an announcement) | ring the line |
| Caller hangs up / presses the transfer digit | `BYE0` (and the call goes back to the dialplan) |

The audio is G.711 mu-law at 8 kHz, which is what the phone line carries anyway, converted to and
from 16 kHz with a windowed-sinc low-pass filter so speech recognition gets clean audio. Asterisk 18
offers 16 kHz linear audio for `externalMedia` but drops it on the way back in, while mu-law works on
every version. A gap in the caller's audio counts as silence, so phones with silence suppression still
end their turns.

### The time on every message

Hermes tells the agent only the date. Asked the time, a small model calls a tool, takes a couple of
seconds, and can still misread its 24-hour answer: "12:38" came out as "ten thirty-eight PM". So each
spoken message goes to the agent stamped with when it was said, in 12-hour time with the zone from
Hermes' `timezone` setting (else this machine's):

```
[Identified by voice: Jesse] [Sunday 13 December 2026, 12:38 pm AEDT] what time is it?
```

The stamp stays in the conversation's history, so earlier messages keep their own times ("you
asked about the train twenty minutes ago") and the prompt cache isn't disturbed: only the newest
message is new. The voice instructions say the newest stamp is now and never to read either tag
aloud; if the model echoes one anyway, it isn't spoken. The voice tag stays first, where the
supernova-memory plugin reads it.

### Keeping the prompt cache warm

Every wake is a new conversation, and its prompt starts with the same 13-30K tokens of system prompt
and tools. On a hybrid model (Qwen 3.5+/4 A3B and similar) llama-server can only reuse that start
from a saved state, and it keeps few enough of them that a long conversation can push the useful one
out: the next wake then reprocesses everything, about 25 s to a minute before the first word.

Install [hermes_llama_cache](https://github.com/JesseCake/hermes_llama_cache) in the voice profile
for this. It keeps the prompt start byte-identical between conversations (this plugin used to) and
saves it on the server, then loads it back into the voice slot whenever a conversation starts:
about 0.3 s, however the slot was used in between. When a speaker hangs up (and no other speaker is
mid-conversation), this plugin asks it to load the start back straight away, so the next wake
continues from the slot with nothing to load. When a call is answered or a speaker wakes, it asks
again: if the slot already holds the start nothing happens, otherwise it's loaded while the
greeting plays and you talk, ready before your first sentence reaches the model. Give the voice agent its own slot (`id_slot` in
the provider's `extra_body`).

### Voice ID

Voice ID uses the 3D-Speaker CAM++ speaker-embedding model through sherpa-onnx (about 70 ms per
utterance on a Jetson CPU). Each person has a set of voiceprints (embeddings of 3-second pieces of
their enrolment speech). An utterance is scored against each person as the mean of its top 3
cosine similarities; the best person is accepted only if their score reaches `threshold` and beats
the next person by `margin`. Within a conversation the answer is sticky: a short "yes" keeps whoever
was recognised before, and switching to someone else needs a strong match on at least 1.2 s of
speech.

Enrolment is a hand-off between the command and the gateway: `intercom enroll` writes a request
file, the next wake on a matching speaker claims it and records instead of chatting, and the command
follows a status file until it's done. Voiceprints are stored per profile in
`<profile home>/supernova_intercom/voices/<person>.json`.

The person travels to the agent only as the `[Identified by voice: Name]` tag: Hermes refuses extra metadata on
messages from adapters like this one, and the speaker stays the conversation's user so the
allowed-speakers list keeps working. [supernova-memory](https://github.com/JesseCake/hermes_supernova_memory)
reads the tag to give each person their own memories.

## Troubleshooting

The voice agent's log is `~/.hermes/profiles/voice/logs/agent.log` (errors also in `errors.log`).
`grep -i intercom` it first, then the speaker or line id.

**The speakers can't connect.**
- Is the listener up? `ss -ltn | grep 10400`. The log says `Supernova intercom: speakers connect on`
  at start, or `cannot listen on ...` if the port is taken.
- Is the plugin enabled? `voice plugins show supernova-intercom`. If an update added a dependency
  that clashes with one Hermes pins, Hermes switches the plugin off instead of breaking the gateway.
  See why with
  `grep -o '"message": "[^"]*supernova[^"]*' ~/.hermes/logs/update_receipts/latest.json`, then
  `voice plugins enable supernova-intercom` and `hermes gateway restart`. (`latest.json` is the last
  rebuild with something to report, so it can still show an old problem; `plugins show` is current.)
- `connection from ... refused (not in allowed_networks)`: the speaker isn't on a private network;
  add its range to `allowed_networks`.
- `bad or missing token`: `token` is set but the speaker doesn't send it.
- A connected speaker logs `speaker kitchen (Kitchen) registered from ...`.

**The speaker says "This speaker isn't allowed to talk to me yet."** Its id isn't allowed: add it to
`SUPERNOVA_INTERCOM_ALLOWED_USERS`, or set `SUPERNOVA_INTERCOM_ALLOW_ALL_USERS=true`, in the voice
profile's `.env`.

**Replies take a minute.** Install hermes_llama_cache (see "Keeping the prompt cache warm") and check
its log lines (`llama-cache: ...`): a changed prompt start is logged with what changed. Once after a
restart or a settings change is normal. Also make sure voice has its own slot and context is at
least 64K per slot.

**It never hangs up, or says "end conversation" out loud.** The model should call `end_conversation`;
the plugin also catches it written as text (`end_conversation written as text; hanging up`). Check
that `tools.tool_search.enabled` is `"off"` so the tool is offered directly. The 30 s idle timeout
always ends the call.

**Voice ID.**
- `voice ID is off (the sherpa-onnx package isn't installed)`: run `voice plugins enable
  supernova-intercom` to install the dependencies, then restart.
- `voice ID on, nobody enrolled yet`: enrol someone.
- `speaker unclear (best jesse 0.31, +0.12, 0.9s)`: the match wasn't confident. Short utterances
  score lower; if it happens often for one person, add voiceprints through the speaker they use
  (`enroll NAME --add --speaker lounge`) or lower `threshold` a little.
- `intercom enroll` waits and nothing happens: the gateway must be running, and you must wake a
  speaker (the right one, with `--speaker`) within `--wait` seconds.

**Announcements don't play.** Deliver from the gateway (cron jobs with `--deliver
supernova_intercom:<id>`); a separate `hermes send` process isn't connected to the speakers. Settings
Hermes reads straight from the process environment come from the *default* profile's `.env` under a
shared gateway, not the voice profile's.

**Transcription fails.** `Parakeet could not load; using Whisper` in the gateway log: the model
didn't download or verify; run `voice intercom setup` again to fetch it, or set `stt.engine:
whisper`. `transcription failed: ...` comes from Hermes' Whisper; check `stt.provider` and that the
faster-whisper model downloaded.

**A name keeps coming out wrong.** Add it: `voice intercom words add Chudney`, then restart the
gateway.

### Phone lines

- **`intercom phone test` says the login was refused.** The user and password must match a
  `[user]` section in `ari.conf`, and `http.conf` must have the HTTP server enabled.
- **Dialling the extension gives a dial tone or silence.** Nothing is connected to the ARI app: is
  the gateway running with `phone.enabled: true`? The log says `Supernova phone: connected to
  Asterisk`. The dialplan's `Stasis(...)` must name the same app (`phone.app`).
- **The call is answered and hung up straight away.** The caller ID isn't one of the lines: the log
  says which number called. Add it as a line, or set `answer_unknown: true`.
- **You can hear the agent but it never hears you** (or the other way round): `rtp_host` must be this
  machine's address as Asterisk sees it (`127.0.0.1` when Asterisk runs on the same machine), and no
  firewall may block UDP between them.

## Development

Run the tests in their own virtual environment (not Hermes'):

```bash
python3 -m venv ~/venvs/intercom-tests
~/venvs/intercom-tests/bin/pip install numpy onnxruntime sherpa-onnx aiohttp pytest
~/venvs/intercom-tests/bin/python -m pytest ~/hermes_supernova_intercom/tests
```

`tests/test_voiceid.py` covers the voiceprint store, matching, sticky identification and the
enrolment hand-off. Given recordings and a model it also runs enrolment and identification end to
end through the real server over TCP, with a simulated speaker streaming the audio (see the top of
the file for `VOICEID_TEST_AUDIO`, `VOICEID_TEST_MODEL` and `VOICEID_TEST_VAD`).

`tests/test_phone.py` runs phone calls against a fake Asterisk (ARI over HTTP and WebSocket, and
RTP): answering, greeting, turns, hang-ups both ways, busy and unknown callers, announcements that
ring the phone, the transfer digit, barge-in, and the mu-law codec and resampler.

| File | What |
| --- | --- |
| `protocol.py` | Frame codec (`<4sI` tag + length), HELO parsing |
| `server.py` | TCP server, endpoint registry, turn-taking state machine (no Hermes imports) |
| `phone.py` | Phone lines: Asterisk ARI, calls, RTP, mu-law and 8/16 kHz conversion |
| `phone_cli.py` | `intercom phone setup` / `test` / `off` |
| `endpointing.py`, `vad.py` | Silero VAD and utterance endpointing |
| `audio.py` | Resampling and decoding to 16 kHz int16 |
| `adapter.py` | The Hermes platform adapter |
| `tts_stream.py` | `intercom_sentences`: sentence-at-a-time speech |
| `tools.py` | `end_conversation`, and hanging up when the model writes it as text |
| `cues.py` | Spoken cues while tools run |
| `guard.py` | Keeps the turn after a hang-up silent; no hang-up after a question |
| `spoken.py` | Strips model reasoning and tags from anything spoken |
| `stt.py` | Speech-to-text: Parakeet download and decoding, the words list, Whisper's prompt |
| `voiceid.py` | Voice ID: model download, voiceprint store, matching, enrolment |
| `enrol.py` | Hand-off between `intercom enroll` and the gateway |
| `cli.py` | `intercom setup` / `disable` / `speakers` / `enroll` / `voices` / `forget` / `words` |
| `scripts/eval_voiceid.py` | Tune voice ID thresholds on your own recordings |

Not ported from Supernova yet: relay sessions (handing a conversation between agents).

## Licence

MIT: see [LICENSE](LICENSE).

This covers the plugin's own code. Piper, the voice ID model (downloaded from the sherpa-onnx
releases) and any Piper voices you use are installed separately and keep their own licences.

The speech-to-text model is [NVIDIA's Parakeet TDT-CTC 110M](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m),
licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), in the int8 ONNX
conversion published by sherpa-onnx; it is downloaded at setup, not included here.
Recent Piper releases are GPL-3.0, so check that licence before bundling Piper with this plugin.
