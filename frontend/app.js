/* 安心退 · 售后 Copilot v2 —— 双页共享前端工具层
 * 约束：零构建、零第三方依赖、零 HTML-string injection（所有动态文本一律 textContent，延续项目 XSS 干净基线）。 */
(function () {
  "use strict";

  const ASC = {};

  /* ------------------------------------------------------------------ DOM 构造 */
  const BOOL_PROPS = { disabled: 1, checked: 1, selected: 1, hidden: 1, required: 1, readOnly: 1 };

  function appendChildren(node, children) {
    if (children === null || children === undefined || children === false) return;
    const list = Array.isArray(children) ? children : [children];
    for (const child of list) {
      if (child === null || child === undefined || child === false) continue;
      node.appendChild(
        typeof child === "string" || typeof child === "number"
          ? document.createTextNode(String(child))
          : child
      );
    }
  }

  /** el("div", { class, text, dataset, onclick, ... }, children) */
  ASC.el = function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const key of Object.keys(attrs)) {
        const value = attrs[key];
        if (value === null || value === undefined || value === false) continue;
        if (key === "class") node.className = value;
        else if (key === "text") node.textContent = value;
        else if (key === "dataset") Object.assign(node.dataset, value);
        else if (key === "style" && typeof value === "object") Object.assign(node.style, value);
        else if (key.indexOf("on") === 0 && typeof value === "function") {
          node.addEventListener(key.slice(2).toLowerCase(), value);
        } else if (BOOL_PROPS[key]) node[key] = Boolean(value);
        else node.setAttribute(key, value === true ? "" : String(value));
      }
    }
    appendChildren(node, children);
    return node;
  };

  ASC.clear = function clear(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  };

  /* ------------------------------------------------------------------ 文案与枚举映射 */
  const ORDER_STATUS = {
    PAID: { label: "待发货", tone: "warn", step: 0 },
    SHIPPED: { label: "运输中", tone: "info", step: 1 },
    DELIVERED: { label: "已签收", tone: "ok", step: 2 },
    REFUNDED: { label: "已退款", tone: "muted", step: 3 },
  };
  const TICKET_STATUS = {
    PENDING: { label: "处理中", tone: "info" },
    INTERCEPTING: { label: "物流拦截中", tone: "info" },
    PENDING_REVIEW: { label: "待人工审核", tone: "warn" },
    ESCALATED: { label: "已转人工", tone: "warn" },
    REJECTED_BY_POLICY: { label: "政策规则驳回", tone: "danger" },
    APPROVED: { label: "已批准退款", tone: "ok" },
    REJECTED: { label: "人工驳回", tone: "danger" },
    CANCELLED: { label: "买家已取消", tone: "muted" },
  };
  const VERDICT = {
    ELIGIBLE: { label: "符合退货条件", tone: "ok" },
    INELIGIBLE: { label: "不符合条件", tone: "danger" },
    NEED_HUMAN: { label: "需人工复核", tone: "warn" },
    INFO_ONLY: { label: "仅政策解答", tone: "muted" },
    BLOCKED: { label: "风控拦截", tone: "danger" },
    NOT_APPLICABLE: { label: "未触发 AI", tone: "muted" },
  };
  const INTENT = {
    policy_qa: "政策问答",
    order_judge: "订单判责",
    handoff: "转人工",
    blocked: "风控拦截",
  };
  const CARRIER = { JD: "京东", SF: "顺丰", YTO: "圆通", ZTO: "中通", EMS: "邮政", STO: "申通" };

  function pick(map, raw) {
    const key = String(raw || "").toUpperCase();
    return map[key] || { label: String(raw || "未知"), tone: "muted" };
  }
  ASC.orderStatus = (s) => pick(ORDER_STATUS, s);
  ASC.ticketStatus = (s) => pick(TICKET_STATUS, s);
  ASC.verdictMeta = (s) => pick(VERDICT, s);
  ASC.verdictToneByLabel = (label) => {
    for (const k of Object.keys(VERDICT)) { if (VERDICT[k].label === label) return VERDICT[k].tone; }
    return "muted";
  };
  ASC.intentLabel = (s) => INTENT[String(s || "")] || String(s || "未知");
  ASC.carrierLabel = (c) => CARRIER[String(c || "").toUpperCase()] || String(c || "未知承运商");

  /** 后端终态集合：APPROVED / REJECTED / CANCELLED */
  ASC.TERMINAL_TICKET = new Set(["APPROVED", "REJECTED", "CANCELLED"]);
  /** 可重新发起售后的状态（与后端 REOPEN_ALLOWED_STATUSES 对齐） */
  ASC.REOPEN_TICKET = new Set(["CANCELLED", "REJECTED", "REJECTED_BY_POLICY"]);
  /** 仍在流转、需坐席或系统继续处理的状态 */
  ASC.OPEN_TICKET = new Set(["PENDING", "INTERCEPTING", "PENDING_REVIEW", "ESCALATED"]);

  ASC.yuan = function yuan(cents) {
    return "¥" + (Number(cents || 0) / 100).toFixed(2);
  };
  ASC.deliveryText = function deliveryText(days) {
    return days === null || days === undefined ? "未签收" : "已签收 " + days + " 天";
  };

  ASC.badge = function badge(meta, prefix) {
    return ASC.el("span", { class: "badge " + (meta.tone || "muted") }, [
      prefix ? ASC.el("span", { class: "badge-prefix", text: prefix + "：" }) : null,
      ASC.el("span", { text: meta.label }),
    ]);
  };

  /* ------------------------------------------------------------------ 网络层 */
  class ApiError extends Error {
    constructor(message, status) {
      super(message);
      this.name = "ApiError";
      this.status = status;
    }
  }
  ASC.ApiError = ApiError;

  function formatDetail(detail) {
    if (!detail) return "";
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d) => (d && d.msg ? String(d.msg) : JSON.stringify(d)))
        .join("；");
    }
    return String(detail);
  }

  async function request(path, opts) {
    const o = opts || {};
    const headers = Object.assign({ "Content-Type": "application/json" }, o.headers || {});
    if (o.token) headers.Authorization = "Bearer " + o.token;

    let resp;
    try {
      resp = await fetch(path, {
        method: o.method || "GET",
        headers: headers,
        body: o.body ? JSON.stringify(o.body) : undefined,
      });
    } catch (err) {
      throw new ApiError("网络异常：无法连接后端服务，请确认 serve.bat / serve.sh 已启动", 0);
    }

    let data = null;
    const ctype = resp.headers.get("content-type") || "";
    if (ctype.indexOf("application/json") >= 0) {
      try {
        data = await resp.json();
      } catch (e) {
        data = null;
      }
    }
    if (!resp.ok) {
      const detail = data && (data.detail || data.message);
      throw new ApiError(
        formatDetail(detail) || "请求失败（HTTP " + resp.status + "）",
        resp.status
      );
    }
    return data || {};
  }

  const tokenCache = new Map();

  /** 演示令牌（仅 dev/test 环境可签发）；内存缓存，401 时自动重签一次。 */
  ASC.getToken = async function getToken(accountId, force) {
    if (!force && tokenCache.has(accountId)) return tokenCache.get(accountId);
    const data = await request("/api/v2/auth/demo-token", {
      method: "POST",
      body: { account_id: accountId },
    });
    tokenCache.set(accountId, data);
    return data;
  };

  ASC.api = async function api(path, opts) {
    const o = opts || {};
    if (!o.accountId) return request(path, o);
    let auth = await ASC.getToken(o.accountId);
    try {
      return await request(path, Object.assign({}, o, { token: auth.token }));
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        auth = await ASC.getToken(o.accountId, true);
        return request(path, Object.assign({}, o, { token: auth.token }));
      }
      throw err;
    }
  };

  /* ------------------------------------------------------------------ Toast */
  function toastHost() {
    let host = document.querySelector(".toast-host");
    if (!host) {
      host = ASC.el("div", { class: "toast-host", "aria-live": "polite", "aria-atomic": "false" });
      document.body.appendChild(host);
    }
    return host;
  }

  ASC.toast = function toast(message, type, timeout) {
    const kind = type || "info";
    const item = ASC.el("div", { class: "toast " + kind, role: "status" }, [
      ASC.el("span", { class: "toast-dot", "aria-hidden": "true" }),
      ASC.el("span", { class: "toast-text", text: String(message || "") }),
    ]);
    toastHost().appendChild(item);
    const ms = timeout || (kind === "error" ? 6500 : 3800);
    window.setTimeout(function () {
      item.classList.add("leaving");
      window.setTimeout(function () {
        if (item.parentNode) item.parentNode.removeChild(item);
      }, 240);
    }, ms);
  };

  /* ------------------------------------------------------------------ Modal（可访问对话框） */
  let activeModalClose = null;

  ASC.closeModal = function closeModal() {
    if (activeModalClose) activeModalClose(null);
  };

  function trapFocus(event, root) {
    const nodes = Array.prototype.slice
      .call(root.querySelectorAll("button, textarea, input, select, [tabindex]"))
      .filter(function (n) {
        return !n.disabled && n.getAttribute("tabindex") !== "-1" && n.offsetParent !== null;
      });
    if (!nodes.length) return;
    const first = nodes[0];
    const last = nodes[nodes.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }

  /**
   * ASC.modal({ title, description, body, confirmText, cancelText, tone, onConfirm })
   * onConfirm 为 async；抛错则弹窗保持打开并显示错误，返回 false 同理。
   */
  ASC.modal = function modal(opts) {
    const o = opts || {};
    return new Promise(function (resolve) {
      const prevFocus = document.activeElement;
      const errBox = ASC.el("p", { class: "modal-error", role: "alert", hidden: true });

      const btnCancel = ASC.el("button", {
        class: "btn ghost",
        type: "button",
        text: o.cancelText || "取消",
      });
      const btnOk = ASC.el("button", {
        class: "btn " + (o.tone === "danger" ? "danger" : ""),
        type: "button",
        text: o.confirmText || "确认",
      });

      const dialog = ASC.el(
        "div",
        { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": o.title || "对话框" },
        [
          ASC.el("header", { class: "modal-head" }, [
            ASC.el("h3", { class: "modal-title", text: o.title || "" }),
            o.description
              ? ASC.el("p", { class: "modal-desc", text: o.description })
              : null,
          ]),
          ASC.el("div", { class: "modal-body" }, [o.body || null, errBox]),
          ASC.el("footer", { class: "modal-foot" }, [btnCancel, btnOk]),
        ]
      );
      const overlay = ASC.el("div", { class: "modal-overlay" }, [dialog]);

      let closed = false;
      let submitting = false;
      function close(result) {
        if (closed || submitting) return;
        closed = true;
        if (activeModalClose === close) activeModalClose = null;
        document.removeEventListener("keydown", onKey, true);
        overlay.classList.add("leaving");
        document.body.classList.remove("modal-open");
        window.setTimeout(function () {
          if (overlay.parentNode) overlay.parentNode.removeChild(overlay);
        }, 200);
        if (prevFocus && typeof prevFocus.focus === "function") prevFocus.focus();
        resolve(result);
      }
      activeModalClose = close;
      function onKey(event) {
        if (event.key === "Escape") {
          event.preventDefault();
          close(null);
        } else if (event.key === "Tab") {
          trapFocus(event, dialog);
        }
      }
      function showError(message) {
        errBox.textContent = String(message || "操作失败");
        errBox.hidden = false;
      }

      btnCancel.addEventListener("click", function () {
        close(null);
      });
      overlay.addEventListener("mousedown", function (event) {
        if (event.target === overlay) close(null);
      });
      btnOk.addEventListener("click", async function () {
        if (!o.onConfirm) {
          close(true);
          return;
        }
        if (submitting) return;
        const label = btnOk.textContent;
        submitting = true;
        btnOk.disabled = true;
        btnCancel.disabled = true;
        btnOk.classList.add("loading");
        btnOk.textContent = "处理中…";
        errBox.hidden = true;
        try {
          const result = await o.onConfirm();
          submitting = false;
          if (result === false) showError("操作未完成，请检查输入后重试");
          else close(result === undefined ? true : result);
        } catch (err) {
          submitting = false;
          showError(err && err.message ? err.message : "操作失败");
        } finally {
          submitting = false;
          btnOk.disabled = false;
          btnCancel.disabled = false;
          btnOk.classList.remove("loading");
          btnOk.textContent = label;
        }
      });

      document.addEventListener("keydown", onKey, true);
      document.body.appendChild(overlay);
      document.body.classList.add("modal-open");
      window.requestAnimationFrame(function () {
        const target =
          dialog.querySelector("[data-autofocus]") ||
          dialog.querySelector("textarea, input, select") ||
          btnOk;
        if (target && typeof target.focus === "function") target.focus();
      });
    });
  };

  /* ------------------------------------------------------------------ 主题与健康信息 */
  function safeStorageGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (e) {
      return null;
    }
  }
  function safeStorageSet(key, value) {
    try {
      window.localStorage.setItem(key, value);
    } catch (e) {
      /* 隐私模式下忽略 */
    }
  }
  function currentTheme() {
    const explicit = document.documentElement.getAttribute("data-theme");
    if (explicit === "dark" || explicit === "light") return explicit;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  ASC.initTheme = function initTheme() {
    const saved = safeStorageGet("asc-theme");
    if (saved === "dark" || saved === "light") {
      document.documentElement.setAttribute("data-theme", saved);
    }
    const btn = document.querySelector("[data-theme-toggle]");
    if (!btn) return;
    const sync = function () {
      btn.setAttribute("aria-pressed", String(currentTheme() === "dark"));
    };
    sync();
    btn.addEventListener("click", function () {
      const next = currentTheme() === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      safeStorageSet("asc-theme", next);
      sync();
    });
  };

  ASC.loadHealth = async function loadHealth() {
    const nodes = Array.prototype.slice.call(document.querySelectorAll("[data-health]"));
    if (!nodes.length) return;
    try {
      const data = await request("/health", {});
      const text =
        "后端环境 " + (data.env || "?") + " · 向量模型 " + (data.embedding_model || "?");
      nodes.forEach(function (n) {
        n.textContent = text;
      });
    } catch (err) {
      nodes.forEach(function (n) {
        n.textContent = "后端未连接（请先运行 serve.bat / serve.sh）";
        n.classList.add("is-offline");
      });
    }
  };

  /* ------------------------------------------------------------------ 通用片段 */
  ASC.emptyState = function emptyState(title, hint) {
    return ASC.el("div", { class: "empty" }, [
      ASC.el("strong", { text: title }),
      hint ? ASC.el("span", { text: hint }) : null,
    ]);
  };

  ASC.skeletonList = function skeletonList(count, height) {
    const wrap = ASC.el("div", { class: "skeleton-list", "aria-hidden": "true" });
    for (let i = 0; i < (count || 3); i++) {
      wrap.appendChild(
        ASC.el("div", { class: "skeleton", style: { height: (height || 96) + "px" } })
      );
    }
    return wrap;
  };

  /** 自适应高度：需补上边框厚度，否则会因 1~2px 溢出常驻纵向滚动条 */
  ASC.autoGrow = function autoGrow(textarea, maxHeight) {
    const limit = maxHeight || 160;
    const border = textarea.offsetHeight - textarea.clientHeight;
    textarea.style.height = "auto";
    const needed = textarea.scrollHeight + border;
    textarea.style.height = Math.min(needed, limit) + "px";
    textarea.style.overflowY = needed > limit ? "auto" : "hidden";
  };

  window.ASC = ASC;
})();
