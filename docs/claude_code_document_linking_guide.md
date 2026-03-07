# Claude Code Documentation & Linking Guide

## 목적
Claude Code가 프로젝트 문서를 생성할 때 **장기적으로 유지 가능한 reference 구조**를 사용하도록 강제한다.

핵심 목표:

- file-level reference를 넘어서 section / paragraph / symbol 단위 linking 사용
- 문서와 코드 간 bidirectional traceability 확보
- 이후 semantic retrieval / memory system 구축 시 chunk 단위 재활용 가능하게 설계

---

# 1. 기본 원칙

Claude는 절대로 파일 이름만 reference 하지 않는다.

❌ Bad:

```text
See auth.md
See retry.py
```

✅ Good:

```text
See auth.md#token-refresh-logic
See src/auth/service.py::refresh_access_token()
```

---

# 2. Reference Granularity 규칙

## File-level (최소 수준)

```text
docs/auth.md
src/auth/service.py
```

허용은 되지만 반드시 더 세밀한 reference를 우선한다.

---

## Section-level (권장)

Markdown heading anchor 사용:

```markdown
## Token Refresh Logic
```

자동 anchor:

```text
#token-refresh-logic
```

reference:

```markdown
See: auth.md#token-refresh-logic
```

---

## Paragraph-level (강력 권장)

각 reasoning paragraph에 anchor 부여:

```markdown
### Refresh token failure mode {#refresh-failure}
```

reference:

```markdown
See: auth-bugs.md#refresh-failure
```

---

## Symbol-level Code Linking (최우선 추천)

line number 대신 symbol 사용:

```text
src/auth/service.py::refresh_access_token()
src/cache/lock.py::acquire_lock()
```

이 방식은 line drift에 강하다.

---

## Line-level (보조적으로만 사용)

필요 시:

```text
src/auth/service.py:L42-L68
```

주의:

- line number는 쉽게 깨진다
- symbol reference와 함께 사용할 것

---

# 3. Paragraph 작성 규격

모든 핵심 paragraph는 하나의 reasoning unit으로 작성한다.

템플릿:

```markdown
### 제목 {#unique-anchor}

설명:
(핵심 reasoning)

Code:
src/module/file.py::symbol_name()

Related:
- other-doc.md#anchor
- another-file.py::symbol()
```

---

# 4. Reference Footer 규칙

각 section 끝에는 반드시 Related block 포함

예:

```markdown
Related:
- auth-bugs.md#redis-lock
- src/cache/lock.py::acquire_lock()
```

---

# 5. Bidirectional Linking 규칙

문서 → 코드

```markdown
Code:
src/auth/service.py::refresh_access_token()
```

코드 → 문서

```python
# docs/auth.md#refresh-failure
```

양방향 연결 유지.

---

# 6. Claude Code Prompt Rules

Claude에게 항상 다음 규칙 적용:

```text
Every paragraph must include:
- paragraph id
- related document anchors
- related code symbols
```

추가 규칙:

```text
Never reference files only.
Always reference exact heading or symbol.
```

---

# 7. Memory-Friendly Writing 규칙

문서 한 paragraph = 하나의 retrieval chunk

좋은 예:

```markdown
### Why Redis lock failed {#redis-lock-failure}

Cause:
Non-atomic SETNX retry collision.

Code:
src/cache/lock.py::acquire_lock()

Related:
bugs/retry.md#duplicate-job-trigger
```

---

# 8. Directory 권장 구조

```text
docs/
  architecture/
  bugs/
  decisions/
  experiments/
```

---

# 9. Best Practice Summary

최적 구조:

paragraph anchor + symbol link + bidirectional reference

즉:

```text
paragraph ↔ symbol ↔ paragraph
```

---

# 10. 최종 Claude Rule

Claude는 문서를 작성할 때:

1. file-only reference 금지
2. paragraph anchor 필수
3. symbol-level code link 우선
4. section footer related block 필수
5. reasoning unit 단위 paragraph 유지

