# text cleanup + the exact string format of the PLUS PRISM release files (format only)
# PLUS https://github.com/nam630/pluralistic_user_summary_public @0f99332f (Apache-2.0, built on OpenRLHF). see THIRD_PARTY.md
import re

_WS=re.compile(r"\s+")


def norm(text):
    """whitespace normalization."""
    return _WS.sub(" ",text).strip()


def clean_response(text):
    """cuts a response at a leaked "Human:" turn."""
    return text.split("Human:")[0].strip() if "Human:" in text else text


def plus_target_prompt(turns):
    out=[]
    for i,(user,assistant) in enumerate(turns):
        out.append(("" if i==0 else " User: ")+user)
        if assistant is not None:
            out.append(" Assistant: "+assistant)
    return "".join(out)


def plus_memory_prompt(turns):
    out=[]
    for user,assistant in turns:
        out.append("user: "+user.replace("\n"," ")+" ")
        if assistant is not None:
            out.append("assistant: "+assistant.replace("\n"," ")+" ")
    return "".join(out)


PAST_BLOCK="\n\n##Past conversation {i}##\n###Prompt### {prompt}\n###Chosen response### {chosen}\n###Rejected response### {rejected}"
FOOTER_PREFIX="\n\nBased on this information, provide a short summary"
_PAST_RE=re.compile(
    r"\n\n##Past conversation (\d+)##\n###Prompt### (.*?)\n###Chosen response### (.*?)\n###Rejected response### (.*?)"
    r"(?=\n\n##Past conversation \d+##\n|"+re.escape(FOOTER_PREFIX)+r")",re.S)


def split_plus_context(context):
    """splits a PLUS context into its past comparisons."""
    f=context.rfind(FOOTER_PREFIX)
    if f<0:
        raise ValueError("footer not found")
    footer=context[f:]
    first=context.find("\n\n##Past conversation 0##\n")
    if first<0 or first>f:
        header,body=context[:f],""
    else:
        header,body=context[:first],context[first:f]+footer
    memories=[]; pos=0
    for m in _PAST_RE.finditer(body):
        if m.start()!=pos:
            raise ValueError("unparsed text between memory blocks")
        idx,prompt,chosen,rejected=m.groups()
        if int(idx)!=len(memories):
            raise ValueError("memory blocks out of order")
        memories.append({"prompt":prompt,"chosen":chosen,"rejected":rejected}); pos=m.end()
    if build_plus_context(header,memories,footer)!=context:
        raise ValueError("context does not rebuild exactly")
    return header,memories,footer


def build_plus_context(header,memories,footer):
    """builds a PLUS-format context from past comparisons."""
    blocks="".join(PAST_BLOCK.format(i=i,prompt=m["prompt"],chosen=m["chosen"],rejected=m["rejected"]) for i,m in enumerate(memories))
    return header+blocks+footer
