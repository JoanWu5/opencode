import { describe, expect, test } from "bun:test"
import { CodeMode } from "@opencode/codemode"
import { CodeModeAgents } from "@opencode/core/codemode/agents"
import { CodeModeExecution } from "@opencode/core/codemode/execution"
import { Agent } from "@opencode/core/agent"
import { SessionMessage } from "@opencode/core/session/message"
import { SessionSchema } from "@opencode/core/session/schema"
import { CallID } from "@opencode/schema/tool"
import { Effect, Result } from "effect"
import { noToolCalls } from "../lib/tool"

const runtime = CodeMode.make({ tools: {}, extensions: [CodeModeAgents.extension] })

const executeWith = (implementation: CodeModeAgents.Implementation | undefined, code: string) =>
  Effect.runPromise(
    runtime.execute(code).pipe(
      Effect.provideService(
        CodeModeAgents.Service,
        CodeModeAgents.Service.of({ register: () => Effect.void, current: Effect.succeed(implementation) }),
      ),
      Effect.provideService(CodeModeExecution.Service, {
        sessionID: SessionSchema.ID.make("ses_test"),
        agent: Agent.ID.make("build"),
        messageID: SessionMessage.ID.make("msg_test"),
        id: CallID.make("call_test"),
        progress: () => Effect.void,
        tool: noToolCalls,
        signal: new AbortController().signal,
      }),
    ),
  )

// No session: the arguments are checked before agent(), agents.start() or llm() look for one.
const execute = (code: string) => executeWith(undefined, code)

const output = (schema: unknown) => {
  const result = CodeModeAgents.output(schema)
  if (Result.isFailure(result)) throw new Error(result.failure)
  return result.success
}

const makeWorker = (
  id: string,
  overrides: Partial<CodeModeAgents.Worker> = {},
  gate?: CodeModeAgents.TurnGate,
): CodeModeAgents.Worker => {
  const wrap = gate ?? ((effect) => effect)
  return {
    id,
    ask: (input) => wrap(overrides.ask ? overrides.ask(input) : Effect.succeed("done"), input.retries ?? 0),
    jobs: overrides.jobs ?? (() => Effect.succeed([])),
    stop: overrides.stop ?? (() => Effect.void),
    close: overrides.close ?? (() => Effect.void),
  }
}

describe("output and check", () => {
  const findings = output({
    type: "object",
    properties: {
      findings: {
        type: "array",
        items: {
          type: "object",
          properties: { file: { type: "string" }, severity: { enum: ["low", "high"] } },
          required: ["file", "severity"],
        },
      },
    },
    required: ["findings"],
  })

  test("accepts a matching value", () => {
    const value = { findings: [{ file: "a.ts", severity: "high" }] }
    expect(CodeModeAgents.check(findings, value)).toEqual(Result.succeed(value))
  })

  test("names every path to fix, for the model to correct", () => {
    const result = CodeModeAgents.check(findings, { findings: [{ file: 1, severity: "urgent" }, {}] })
    expect(Result.isFailure(result)).toBe(true)
    if (Result.isSuccess(result)) return
    expect(result.failure).toContain("findings[0].file")
    expect(result.failure).toContain("findings[0].severity")
    expect(result.failure).toContain("findings[1]")
  })

  test("wraps a non-object root for the model and unwraps it for the script", () => {
    const schema = output({
      type: "array",
      items: { type: "object", properties: { file: { type: "string" } }, required: ["file"] },
    })
    expect(schema.wrapped).toBe(true)
    expect(schema.json.required).toEqual(["value"])
    expect(CodeModeAgents.check(schema, { value: [{ file: "a.ts" }] })).toEqual(Result.succeed([{ file: "a.ts" }]))
  })

  test("keeps pattern in JSON Schema for the model without failing compilation", () => {
    const schema = output({
      type: "object",
      properties: {
        code: { type: "string", pattern: "^[A-Z]{3}$" },
        count: { type: "integer", minimum: 0 },
      },
      required: ["code", "count"],
    })
    expect(CodeModeAgents.check(schema, { code: "ABC", count: 1 })).toEqual(Result.succeed({ code: "ABC", count: 1 }))
    expect(Result.isFailure(CodeModeAgents.check(schema, { code: "ABC", count: -1 }))).toBe(true)
  })

  test("rejects what is not a usable schema before any model call", () => {
    expect(Result.isFailure(CodeModeAgents.output("findings"))).toBe(true)
    expect(Result.isFailure(CodeModeAgents.output([{ type: "string" }]))).toBe(true)
  })
})

describe("agent(), agents.start() and llm() arguments", () => {
  const failure = async (code: string) => {
    const result = await execute(code)
    if (result.ok) throw new Error("expected failure")
    return result.error.message
  }

  test("an empty prompt, unknown option or bad schema fails with what to change", async () => {
    expect(await failure(`await agent("x")`)).toContain("not available in this session")
    expect(await failure(`await agent("")`)).toContain("non-empty prompt")
    expect(await failure(`await agent("x", { shema: {} })`)).toContain(
      "valid options: agent, model, effort, label, schema, retries",
    )
    expect(await failure(`await agents.start({ unknown: true })`)).toContain(
      "valid options: agent, model, effort, label",
    )
    expect(await failure(`await llm("x", { schema: "string" })`)).toContain("schema must be a JSON Schema object")
    expect(await failure(`await llm("x", { effort: "turbo" })`)).toContain("valid options:")
  })

  test("handle.ask() validates prompt, options, retries, and schema", async () => {
    const impl: CodeModeAgents.Implementation = {
      start: () => Effect.succeed(makeWorker("w1")),
      llm: () => Effect.succeed("done"),
    }
    const checkFail = async (code: string) => {
      const result = await executeWith(impl, `const w = await agents.start()\n${code}`)
      if (result.ok) throw new Error("expected failure")
      return result.error.message
    }
    expect(await checkFail(`await w.ask("")`)).toContain("non-empty prompt")
    expect(await checkFail(`await w.ask("x", { bogus: 1 })`)).toContain("valid options: schema, retries")
    expect(await checkFail(`await w.ask("x", { retries: 4 })`)).toContain("valid options: schema, retries")
    expect(await checkFail(`await w.ask("x", { schema: "bad" })`)).toContain("schema must be a JSON Schema object")
  })
})

describe("agent(), agents.start() and llm() runs", () => {
  const barrier = (size: number) => {
    let entered = 0
    const release = Promise.withResolvers<void>()
    return () => {
      entered++
      if (entered === size) release.resolve()
      return release.promise
    }
  }

  const implementation = (overrides: Partial<CodeModeAgents.Implementation>): CodeModeAgents.Implementation => ({
    start: (input) => Effect.succeed(makeWorker("w1", {}, input.gate)),
    llm: () => Effect.succeed("done"),
    ...overrides,
  })

  test("runs more than 16 agents at once", async () => {
    const enter = barrier(20)
    const calls = Array.from({ length: 20 }, (_, index) => `agent("task ${index}")`)
    const result = await executeWith(
      implementation({
        start: (input) => Effect.succeed(makeWorker("w", { ask: () => Effect.promise(enter) }, input.gate)),
      }),
      `return (await Promise.all([${calls.join(", ")}])).length`,
    )
    expect(result).toMatchObject({ ok: true, value: 20 })
  })

  test("runs more than 32 llm() calls at once", async () => {
    const enter = barrier(40)
    const calls = Array.from({ length: 40 }, (_, index) => `llm("task ${index}")`)
    const result = await executeWith(
      implementation({ llm: () => Effect.promise(enter) }),
      `return (await Promise.all([${calls.join(", ")}])).length`,
    )
    expect(result).toMatchObject({ ok: true, value: 40 })
  })

  test("has no total call cap", async () => {
    const result = await executeWith(
      implementation({}),
      ["let count = 0", ...Array.from({ length: 101 }, () => `await agent("task")\ncount++`), "return count"].join(
        "\n",
      ),
    )
    expect(result).toMatchObject({ ok: true, value: 101 })
  })

  test("stops starting calls after a usage or rate limit across agent(), w.ask(), agents.start() and llm()", async () => {
    let calls = 0
    const result = await executeWith(
      implementation({
        start: (input) =>
          Effect.succeed(
            makeWorker(
              "w_limit",
              {
                ask: () =>
                  Effect.suspend(() => {
                    calls++
                    return Effect.fail(new CodeModeAgents.CallError({ message: "rate limited", limit: true }))
                  }),
              },
              input.gate,
            ),
          ),
        llm: () => {
          calls++
          return Effect.succeed("unexpected")
        },
      }),
      [
        `const w = await agents.start()`,
        `try { await w.ask("first", { retries: 3 }) } catch {}`,
        `const errors = []`,
        `try { await w.ask("second") } catch (e) { errors.push(e.message) }`,
        `try { await agents.start() } catch (e) { errors.push(e.message) }`,
        `try { await llm("third") } catch (e) { errors.push(e.message) }`,
        `return errors`,
      ].join("\n"),
    )
    expect(calls).toBe(1)
    expect(result).toMatchObject({
      ok: true,
      value: [
        "agent() was not started: an earlier call hit a limit (rate limited).",
        "agent() was not started: an earlier call hit a limit (rate limited).",
        "llm() was not started: an earlier call hit a limit (rate limited).",
      ],
    })
  })

  test("retries non-limit failures in llm() and w.ask()", async () => {
    let llmCalls = 0
    let askCalls = 0
    const result = await executeWith(
      implementation({
        start: (input) =>
          Effect.succeed(
            makeWorker(
              "w_retry",
              {
                ask: () =>
                  Effect.suspend(() => {
                    askCalls++
                    if (askCalls < 2)
                      return Effect.fail(new CodeModeAgents.CallError({ message: "transient", limit: false }))
                    return Effect.succeed("ask-ok")
                  }),
              },
              input.gate,
            ),
          ),
        llm: () =>
          Effect.suspend(() => {
            llmCalls++
            if (llmCalls < 3) return Effect.fail(new CodeModeAgents.CallError({ message: "temporary", limit: false }))
            return Effect.succeed("llm-ok")
          }),
      }),
      `const w = await agents.start()\nreturn [await w.ask("go", { retries: 2 }), await llm("task", { retries: 2 })]`,
    )
    expect(askCalls).toBe(2)
    expect(llmCalls).toBe(3)
    expect(result).toMatchObject({ ok: true, value: ["ask-ok", "llm-ok"] })
  })

  test("exposes id, ask, jobs, stop, close and auto-closes handles on return and error", async () => {
    const events: Array<string> = []
    let nextID = 0
    const impl = implementation({
      start: (input) =>
        Effect.sync(() => {
          const id = `w_${++nextID}`
          return makeWorker(
            id,
            {
              ask: (askInput) => Effect.succeed(`${id}:${askInput.message}`),
              jobs: () =>
                Effect.succeed([
                  { id: "sh_1", kind: "shell", title: "sleep 1", command: "sleep 1", status: "running", startedAt: 10 },
                  { id: "cm_1", kind: "codemode", title: "Code Mode script", status: "running", startedAt: 20 },
                ]),
              stop: () => Effect.sync(() => void events.push(`stop:${id}`)),
              close: () => Effect.sync(() => void events.push(`close:${id}`)),
            },
            input.gate,
          )
        }),
    })
    const ok = await executeWith(
      impl,
      [
        `const w = await agents.start({ label: "worker" })`,
        `const reply = await w.ask("hello")`,
        `const running = await w.jobs()`,
        `await w.stop()`,
        `return { id: w.id, reply, running }`,
      ].join("\n"),
    )
    expect(ok).toMatchObject({
      ok: true,
      value: {
        id: "w_1",
        reply: "w_1:hello",
        running: [
          { id: "sh_1", kind: "shell", title: "sleep 1", command: "sleep 1", status: "running", startedAt: 10 },
          { id: "cm_1", kind: "codemode", title: "Code Mode script", status: "running", startedAt: 20 },
        ],
      },
    })
    const failed = await executeWith(impl, `await agents.start()\nthrow new Error("boom")`)
    expect(failed.ok).toBe(false)
    expect(events).toEqual(["stop:w_1", "close:w_1", "close:w_2"])
  })
})

describe("instructions", () => {
  test("hides agent() and agents.start() when subagent spawning is denied", async () => {
    const full = await Effect.runPromise(CodeModeAgents.instructions(true, true)[0]!.read)
    const llmOnly = await Effect.runPromise(CodeModeAgents.instructions(true, false)[0]!.read)
    expect(typeof full === "string" && full).toContain("agents.start(")
    expect(typeof full === "string" && full).toContain("Handles close automatically when `execute` returns")
    expect(typeof llmOnly === "string" && llmOnly).toContain("llm(")
    expect(typeof llmOnly === "string" && llmOnly).not.toContain("agents.start(")
    expect(typeof llmOnly === "string" && llmOnly).not.toContain("await agent(")
  })
})

describe("sessionMarker and isClosedWorker", () => {
  test("keys closed state strictly on durable closed: true rather than openWorkers membership", () => {
    const id = "ses_worker_marker"
    const unclosed = { [CodeModeAgents.METADATA_KEY]: { childID: id, structured: false } }
    const closed = { [CodeModeAgents.METADATA_KEY]: { childID: id, structured: false, closed: true } }

    expect(CodeModeAgents.sessionMarker(id, unclosed)).toEqual({ childID: id, structured: false })
    expect(CodeModeAgents.sessionMarker(id, closed)).toEqual({ childID: id, structured: false, closed: true })
    expect(CodeModeAgents.isClosedWorker(id, unclosed)).toBe(false)
    expect(CodeModeAgents.isClosedWorker(id, closed)).toBe(true)
    expect(CodeModeAgents.isClosedWorker("ses_other", closed)).toBe(false)
  })
})
