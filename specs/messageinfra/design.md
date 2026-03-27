# MessageInfra - 技术设计文档

## 1. 系统架构概览

### 1.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           OpenClaw / 用户 Agent                          │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                ┌────────────┴────────────┐
                │                         │
         [Python Library API]      [HTTP REST API]
                │                         │ (可选)
                └────────────┬────────────┘
                             │
┌────────────────────────────┴────────────────────────────────────────────┐
│                        MessageInfra Runtime                              │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                    Arcana Runtime + Budget                        │  │
│  │  ┌─────────────────────────────────────────────────────────────┐ │  │
│  │  │           TeamOrchestrator + MessageBus                      │ │  │
│  │  │                                                               │ │  │
│  │  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │ │  │
│  │  │  │ Intake   │  │ Filter   │  │ Analyzer │  │ Integra- │    │ │  │
│  │  │  │ Agent    │→→│ Agent    │→→│ Agent    │→→│ tor      │    │ │  │
│  │  │  │          │  │          │  │          │  │ Agent    │    │ │  │
│  │  │  │ [Norm-   │  │ [Relevance│ │ [Classify│  │ [Cluster │    │ │  │
│  │  │  │ alize]   │  │  Score]  │  │  Extract]│  │  Merge]  │    │ │  │
│  │  │  └──────────┘  └──────────┘  └──────────┘  └──────────┘    │ │  │
│  │  │                                                               │ │  │
│  │  │  Tool Pool: ────────────────────────────────────────────    │ │  │
│  │  │   • source_adapter_tool                                      │ │  │
│  │  │   • deduplication_tool                                       │ │  │
│  │  │   • relevance_scorer_tool                                    │ │  │
│  │  │   • classifier_tool                                          │ │  │
│  │  │   • entity_extractor_tool                                    │ │  │
│  │  │   • sentiment_analyzer_tool                                  │ │  │
│  │  │   • summarizer_tool                                          │ │  │
│  │  │   • clustering_tool                                          │ │  │
│  │  │   • memory_search_tool                                       │ │  │
│  │  │   • memory_store_tool                                        │ │  │
│  │  └─────────────────────────────────────────────────────────────┘ │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                                                           │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                    Memory System (Arcana)                         │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────┐    │  │
│  │  │ Working Mem  │  │ Long-term    │  │ Episodic Memory     │    │  │
│  │  │ (In-Memory)  │  │ Memory       │  │ (SQLite)            │    │  │
│  │  │              │  │ (SQLite)     │  │                     │    │  │
│  │  │ • 当前批次   │  │ • 用户偏好   │  │ • 历史信息          │    │  │
│  │  │ • 临时状态   │  │ • 分类模板   │  │ • 趋势数据          │    │  │
│  │  │ • Agent上下文│  │ • 实体库     │  │ • 集群历史          │    │  │
│  │  └──────────────┘  └──────────────┘  └─────────────────────┘    │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                                                           │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                  Source Adapters (可插拔)                         │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────┐    │  │
│  │  │ RSS/Atom     │  │ Telegram     │  │ Generic REST API    │    │  │
│  │  │ Adapter      │  │ Adapter      │  │ Adapter             │    │  │
│  │  └──────────────┘  └──────────────┘  └─────────────────────┘    │  │
│  │        ↓                  ↓                      ↓                 │  │
│  │  ┌──────────────────────────────────────────────────────────┐    │  │
│  │  │         Unified Message Format (Pydantic)                 │    │  │
│  │  └──────────────────────────────────────────────────────────┘    │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                                                           │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │               LLM Providers (Fallback Chain)                      │  │
│  │   DeepSeek (default) → OpenAI (fallback) → Anthropic (final)     │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                                                           │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                   Trace & Observability                           │  │
│  │   • JSONL trace logs (arcana native)                             │  │
│  │   • Structured logging (Python logging)                          │  │
│  │   • Metrics export (Prometheus format, optional)                 │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────┘
```

### 1.2 信息处理流程

```
输入信息
   │
   ↓
┌──────────────────┐
│ Intake Agent     │  标准化输入,识别信息源
│                  │  → 调用source_adapter_tool
└────────┬─────────┘
         │
         ↓
┌──────────────────┐
│ Filter Agent     │  过滤噪音,评估相关性
│                  │  → deduplication_tool
│                  │  → relevance_scorer_tool
└────────┬─────────┘  → memory_search_tool (查重)
         │
         ↓ (通过过滤的信息)
┌──────────────────┐
│ Analyzer Agent   │  深度分析
│                  │  → classifier_tool (主题/类型/紧急度)
│                  │  → entity_extractor_tool
│                  │  → sentiment_analyzer_tool
│                  │  → summarizer_tool
└────────┬─────────┘
         │
         ↓
┌──────────────────┐
│ Integrator Agent │  整合关联信息
│                  │  → clustering_tool
│                  │  → memory_search_tool (查找相关)
│                  │  → memory_store_tool (存储结果)
└────────┬─────────┘
         │
         ↓
   处理结果返回
```

## 2. Agent Team 设计

### 2.1 Agent配置总览

| Agent | 角色 | 主要工具 | ReAct模式 | 输出 |
|-------|------|----------|-----------|------|
| **IntakeAgent** | 信息接收与标准化 | source_adapter_tool | 简单推理 | NormalizedMessage |
| **FilterAgent** | 噪音过滤与去重 | deduplication_tool, relevance_scorer_tool, memory_search_tool | 中等推理 | FilterDecision |
| **AnalyzerAgent** | 深度分析与分类 | classifier_tool, entity_extractor_tool, sentiment_analyzer_tool, summarizer_tool | 复杂推理 | AnalysisResult |
| **IntegratorAgent** | 信息整合与聚类 | clustering_tool, memory_search_tool, memory_store_tool | 复杂推理 | IntegrationResult |

### 2.2 IntakeAgent (接收代理)

**职责**: 标准化来自不同源的输入信息,转换为统一格式

**Prompt策略**:
```python
INTAKE_PROMPT = """你是信息接收专家,负责标准化各种来源的信息。

你的任务:
1. 识别信息源类型(RSS/Telegram/REST API)
2. 调用相应的source_adapter_tool将原始数据转换为标准格式
3. 验证必需字段完整性(content, timestamp, source_id)
4. 提取基础元数据(作者、URL、媒体文件等)

工作原则:
- 保留原始信息,不做过滤或判断
- 如果信息格式损坏,尽可能修复
- 如果无法解析,标记为"unparseable"但仍传递下游
- 批量处理时独立处理每条信息,一条失败不影响其他

输出格式: NormalizedMessage
"""
```

**ReAct配置**:
- **max_iterations**: 3 (一般1-2次即可完成)
- **tools**: `[source_adapter_tool]`
- **response_format**: `NormalizedMessage`

**思考模式示例**:
```
Thought: 收到一条RSS feed条目,需要标准化格式
Action: source_adapter_tool(source_type="rss", raw_data={...})
Observation: 成功转换,提取到标题、链接、发布时间
Thought: 格式完整,可以输出标准消息
Output: NormalizedMessage(...)
```

### 2.3 FilterAgent (过滤代理)

**职责**: 评估信息相关性,过滤噪音和重复内容

**Prompt策略**:
```python
FILTER_PROMPT = """你是信息过滤专家,负责识别噪音和重复内容。

你的任务:
1. 使用deduplication_tool检查内容是否与历史重复
2. 使用relevance_scorer_tool评估信息相关性(基于用户偏好)
3. 使用memory_search_tool查询用户的过滤规则和黑名单
4. 综合判断是否应该保留该信息

过滤标准:
- 相关性分数 < 0.3: 过滤(低相关)
- 语义相似度 > 0.9: 过滤(重复)
- 命中黑名单关键词: 过滤
- 来源在黑名单: 过滤
- 其他情况: 保留

特殊处理:
- 高紧急度信息(如告警): 降低过滤阈值
- 用户明确关注的主题: 优先保留
- 边界情况: 倾向于保留(false positive优于false negative)

输出格式: FilterDecision (包含keep/filter + reason + scores)
"""
```

**ReAct配置**:
- **max_iterations**: 5
- **tools**: `[deduplication_tool, relevance_scorer_tool, memory_search_tool]`
- **response_format**: `FilterDecision`

**思考模式示例**:
```
Thought: 需要判断这条技术新闻是否相关
Action: memory_search_tool(query="user_preferences", filter={"category": "topics"})
Observation: 用户关注Python、AI、分布式系统
Thought: 这条新闻是关于Rust的,可能相关性较低
Action: relevance_scorer_tool(content="...", user_interests=["Python", "AI", ...])
Observation: 相关性分数0.25
Action: deduplication_tool(content="...")
Observation: 无重复
Thought: 相关性低于阈值0.3,应过滤
Output: FilterDecision(keep=False, reason="low_relevance", relevance_score=0.25)
```

### 2.4 AnalyzerAgent (分析代理)

**职责**: 深度分析信息,提取洞察和元数据

**Prompt策略**:
```python
ANALYZER_PROMPT = """你是信息分析专家,负责深度理解和提取信息价值。

你的任务:
1. 使用classifier_tool对信息分类(主题、类型、紧急度)
2. 使用entity_extractor_tool提取关键实体(人、组织、地点、日期等)
3. 使用sentiment_analyzer_tool分析情感倾向
4. 使用summarizer_tool生成多层次摘要
5. 综合以上结果,形成完整分析报告

分析维度:
- 主题分类: 技术/商业/个人/娱乐等(多标签)
- 信息类型: 新闻/通知/请求/更新/讨论等
- 紧急程度:
  * HIGH: 需要24小时内响应的
  * MEDIUM: 本周内需关注的
  * LOW: 一般性信息
- 情感: positive/negative/neutral + 强度(0-1)
- 实体: 结构化提取,包含类型和置信度

摘要层次:
- oneline: 一句话概括(< 20字)
- brief: 简要说明(< 100字)
- detailed: 详细摘要(< 300字)

注意事项:
- 对于技术内容,保留关键术语(不要过度简化)
- 对于多主题内容,标记所有相关主题
- 紧急度判断要结合时间敏感性(截止日期、事件发生时间)
- 情感分析要区分"内容情感"和"对用户的影响"

输出格式: AnalysisResult
"""
```

**ReAct配置**:
- **max_iterations**: 8
- **tools**: `[classifier_tool, entity_extractor_tool, sentiment_analyzer_tool, summarizer_tool]`
- **response_format**: `AnalysisResult`

**思考模式示例**:
```
Thought: 收到一条关于Python 3.13发布的新闻,需要全面分析
Action: classifier_tool(content="...", categories=["topics", "type", "urgency"])
Observation: topics=["technology", "programming"], type="news", urgency="medium"
Thought: 识别为技术新闻,中等紧急度,现在提取关键实体
Action: entity_extractor_tool(content="...")
Observation: entities=[{"text": "Python 3.13", "type": "SOFTWARE"}, {"text": "October 2024", "type": "DATE"}]
Thought: 提取到版本号和发布时间,继续分析情感
Action: sentiment_analyzer_tool(content="...")
Observation: sentiment="positive", intensity=0.7, reason="强调性能提升和新特性"
Thought: 现在生成多层次摘要
Action: summarizer_tool(content="...", levels=["oneline", "brief", "detailed"])
Observation: {...}
Thought: 所有分析完成,整合结果
Output: AnalysisResult(classification={...}, entities=[...], sentiment={...}, summary={...})
```

### 2.5 IntegratorAgent (整合代理)

**职责**: 识别相关信息,创建集群和统一视图

**Prompt策略**:
```python
INTEGRATOR_PROMPT = """你是信息整合专家,负责发现关联和构建知识图谱。

你的任务:
1. 使用memory_search_tool查找与当前信息相关的历史信息
2. 使用clustering_tool判断是否应该加入现有集群或创建新集群
3. 生成集群的统一摘要和时间线
4. 使用memory_store_tool持久化集群信息和分析结果

整合策略:
- 相关性判断依据:
  * 共享关键实体(人、组织、项目)
  * 主题重叠度 > 60%
  * 时间窗口内(默认7天,可配置)
  * 因果关系或引用关系
- 集群类型:
  * Event Cluster: 同一事件的多个报道
  * Topic Cluster: 同一话题的持续讨论
  * Thread Cluster: 对话或邮件线程
  * Project Cluster: 同一项目的相关信息

统一视图生成:
- 时间线: 按时间排序所有相关信息
- 关键要点: 提取集群中的核心信息(去重)
- 来源追踪: 记录每条信息的原始来源
- 演化摘要: 描述事态发展或讨论走向

存储策略:
- 每条信息的分析结果存入episodic memory
- 集群元数据和统一视图存入long-term memory
- 更新用户偏好和实体知识库

输出格式: IntegrationResult
"""
```

**ReAct配置**:
- **max_iterations**: 10
- **tools**: `[clustering_tool, memory_search_tool, memory_store_tool]`
- **response_format**: `IntegrationResult`

**思考模式示例**:
```
Thought: 收到一条关于某开源项目的issue讨论,需要查找相关信息
Action: memory_search_tool(query="project_name", time_window="7d", top_k=10)
Observation: 找到5条相关信息,包括项目发布公告和其他讨论
Thought: 这些信息应该聚类,判断是否已有集群
Action: clustering_tool(current_message={...}, candidates=[...], action="find_or_create")
Observation: 找到cluster_id="proj_xyz_v2.0",应加入此集群
Thought: 更新集群,重新生成统一视图
Action: clustering_tool(cluster_id="proj_xyz_v2.0", message={...}, action="add_and_summarize")
Observation: 集群已更新,新的统一摘要生成
Thought: 持久化结果
Action: memory_store_tool(type="episodic", data={...})
Observation: 存储成功
Action: memory_store_tool(type="long_term", data={"cluster": {...}})
Observation: 存储成功
Thought: 整合完成
Output: IntegrationResult(cluster_id="...", unified_view={...}, timeline=[...])
```

## 3. 数据模型设计

### 3.1 核心Pydantic Models

```python
from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional, List, Dict, Any
from datetime import datetime
from enum import Enum

# ============================================================================
# 输入模型
# ============================================================================

class SourceType(str, Enum):
    RSS = "rss"
    TELEGRAM = "telegram"
    REST_API = "rest_api"
    EMAIL = "email"  # 未来扩展
    DISCORD = "discord"  # 未来扩展

class RawMessage(BaseModel):
    """原始输入信息"""
    source: SourceType
    raw_data: Dict[str, Any]
    received_at: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        json_schema_extra = {
            "example": {
                "source": "rss",
                "raw_data": {
                    "title": "Python 3.13 Released",
                    "link": "https://...",
                    "published": "2024-10-01T12:00:00Z"
                }
            }
        }

# ============================================================================
# Intake Agent 输出
# ============================================================================

class NormalizedMessage(BaseModel):
    """标准化后的消息"""
    message_id: str = Field(description="唯一标识,格式: {source}:{source_id}:{timestamp}")
    source: SourceType
    source_id: str = Field(description="来源系统中的ID")
    content: str = Field(description="主要文本内容")
    title: Optional[str] = None
    url: Optional[str] = None
    author: Optional[str] = None
    timestamp: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # 用于后续处理
    raw_message: Optional[RawMessage] = None

# ============================================================================
# Filter Agent 输出
# ============================================================================

class FilterDecision(BaseModel):
    """过滤决策"""
    message_id: str
    keep: bool = Field(description="是否保留该信息")
    reason: str = Field(description="决策原因")
    relevance_score: float = Field(ge=0.0, le=1.0, description="相关性评分")
    duplicate_score: float = Field(ge=0.0, le=1.0, description="重复度评分,1.0=完全重复")
    filter_tags: List[str] = Field(default_factory=list, description="过滤标签,如 ['low_relevance', 'spam']")

    # 如果keep=True,携带原始消息
    message: Optional[NormalizedMessage] = None

# ============================================================================
# Analyzer Agent 输出
# ============================================================================

class UrgencyLevel(str, Enum):
    HIGH = "high"      # 24小时内需响应
    MEDIUM = "medium"  # 本周内需关注
    LOW = "low"        # 一般性信息

class MessageType(str, Enum):
    NEWS = "news"
    NOTIFICATION = "notification"
    REQUEST = "request"
    UPDATE = "update"
    DISCUSSION = "discussion"
    ALERT = "alert"

class Classification(BaseModel):
    """分类结果"""
    topics: List[str] = Field(description="主题标签,如 ['technology', 'python', 'release']")
    message_type: MessageType
    urgency: UrgencyLevel
    confidence: float = Field(ge=0.0, le=1.0, description="分类置信度")

class Entity(BaseModel):
    """实体提取"""
    text: str
    type: str = Field(description="实体类型: PERSON/ORG/LOCATION/DATE/SOFTWARE/PROJECT等")
    confidence: float = Field(ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

class Sentiment(BaseModel):
    """情感分析"""
    polarity: Literal["positive", "negative", "neutral"]
    intensity: float = Field(ge=0.0, le=1.0, description="情感强度")
    reason: Optional[str] = None

class Summary(BaseModel):
    """多层次摘要"""
    oneline: str = Field(max_length=100, description="一句话概括")
    brief: str = Field(max_length=500, description="简要说明")
    detailed: str = Field(max_length=1500, description="详细摘要")

class AnalysisResult(BaseModel):
    """完整分析结果"""
    message_id: str
    classification: Classification
    entities: List[Entity] = Field(default_factory=list)
    sentiment: Sentiment
    summary: Summary
    keywords: List[str] = Field(default_factory=list, description="提取的关键词")

    # 携带原始和过滤决策
    message: NormalizedMessage
    filter_decision: FilterDecision

# ============================================================================
# Integrator Agent 输出
# ============================================================================

class ClusterType(str, Enum):
    EVENT = "event"        # 同一事件
    TOPIC = "topic"        # 同一话题
    THREAD = "thread"      # 对话线程
    PROJECT = "project"    # 项目相关

class TimelineEntry(BaseModel):
    """时间线条目"""
    timestamp: datetime
    message_id: str
    summary: str
    source: SourceType

class UnifiedView(BaseModel):
    """统一视图"""
    cluster_id: str
    cluster_type: ClusterType
    title: str = Field(description="集群标题,概括所有信息")
    summary: str = Field(description="集群摘要,合并关键信息")
    timeline: List[TimelineEntry] = Field(description="时间线排序")
    key_entities: List[Entity] = Field(description="集群关键实体")
    sources: List[str] = Field(description="来源列表")
    message_count: int
    created_at: datetime
    updated_at: datetime

class IntegrationResult(BaseModel):
    """整合结果"""
    message_id: str
    cluster_id: Optional[str] = Field(description="所属集群ID,None表示独立信息")
    is_new_cluster: bool = Field(description="是否创建了新集群")
    related_message_ids: List[str] = Field(default_factory=list, description="相关信息ID列表")
    unified_view: Optional[UnifiedView] = None

    # 携带完整分析结果
    analysis: AnalysisResult

# ============================================================================
# 最终输出模型
# ============================================================================

class ProcessedMessage(BaseModel):
    """完整处理结果 - 返回给用户的最终格式"""
    message_id: str
    original: NormalizedMessage
    filtered: bool = Field(description="是否通过过滤")
    filter_reason: Optional[str] = None

    # 如果filtered=True,以下字段为None
    classification: Optional[Classification] = None
    entities: Optional[List[Entity]] = None
    sentiment: Optional[Sentiment] = None
    summary: Optional[Summary] = None
    keywords: Optional[List[str]] = None

    # 整合信息
    cluster_id: Optional[str] = None
    unified_view: Optional[UnifiedView] = None
    related_messages: Optional[List[str]] = None

    # 元数据
    processing_time_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class BatchProcessResult(BaseModel):
    """批量处理结果"""
    task_id: str
    total_count: int
    processed_count: int
    filtered_count: int
    error_count: int
    messages: List[ProcessedMessage]
    statistics: Dict[str, Any] = Field(description="统计信息,如主题分布、来源分布等")
    processing_time_ms: float

# ============================================================================
# 配置模型
# ============================================================================

class FilterConfig(BaseModel):
    """过滤配置"""
    relevance_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    duplicate_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    blacklist_keywords: List[str] = Field(default_factory=list)
    blacklist_sources: List[str] = Field(default_factory=list)
    whitelist_topics: List[str] = Field(default_factory=list)

class ClusterConfig(BaseModel):
    """聚类配置"""
    time_window_days: int = Field(default=7, ge=1, le=90)
    topic_overlap_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    max_cluster_size: int = Field(default=50, ge=1)
    auto_archive_after_days: int = Field(default=30)

class MessageInfraConfig(BaseModel):
    """系统配置"""
    # LLM配置
    default_provider: str = "deepseek"
    fallback_providers: List[str] = ["openai", "anthropic"]
    max_tokens: int = 4096
    temperature: float = 0.7

    # 处理配置
    filter_config: FilterConfig = Field(default_factory=FilterConfig)
    cluster_config: ClusterConfig = Field(default_factory=ClusterConfig)

    # 性能配置
    max_batch_size: int = 100
    timeout_seconds: int = 30
    max_concurrent_tasks: int = 10

    # 存储配置
    sqlite_path: str = "./messageinfra.db"
    trace_log_path: str = "./traces"

    # Agent配置
    agent_budget: Dict[str, Any] = Field(default_factory=lambda: {
        "max_cost_usd": 1.0,
        "max_requests": 100
    })
```

### 3.2 数据库Schema (SQLite)

```sql
-- ============================================================================
-- Long-term Memory: 用户偏好和知识库
-- ============================================================================

CREATE TABLE user_preferences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,  -- 'topics' / 'sources' / 'filters'
    key TEXT NOT NULL,
    value TEXT NOT NULL,  -- JSON格式
    confidence REAL DEFAULT 1.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(category, key)
);

CREATE TABLE entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    type TEXT NOT NULL,  -- PERSON/ORG/SOFTWARE等
    canonical_name TEXT,  -- 标准化名称
    metadata TEXT,  -- JSON格式额外信息
    first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    mention_count INTEGER DEFAULT 1,
    UNIQUE(text, type)
);

-- ============================================================================
-- Episodic Memory: 历史信息和处理结果
-- ============================================================================

CREATE TABLE messages (
    message_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,  -- 用于去重
    title TEXT,
    url TEXT,
    author TEXT,
    timestamp TIMESTAMP NOT NULL,
    received_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metadata TEXT,  -- JSON格式

    -- 处理结果
    filtered BOOLEAN NOT NULL,
    filter_reason TEXT,
    relevance_score REAL,

    -- 分析结果
    classification TEXT,  -- JSON格式
    entities TEXT,  -- JSON格式
    sentiment TEXT,  -- JSON格式
    summary TEXT,  -- JSON格式
    keywords TEXT,  -- JSON格式

    -- 整合结果
    cluster_id TEXT,

    -- 索引
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_messages_timestamp ON messages(timestamp DESC);
CREATE INDEX idx_messages_source ON messages(source, timestamp DESC);
CREATE INDEX idx_messages_content_hash ON messages(content_hash);
CREATE INDEX idx_messages_cluster_id ON messages(cluster_id);

-- ============================================================================
-- Clusters: 信息集群
-- ============================================================================

CREATE TABLE clusters (
    cluster_id TEXT PRIMARY KEY,
    cluster_type TEXT NOT NULL,  -- event/topic/thread/project
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    key_entities TEXT,  -- JSON格式
    sources TEXT,  -- JSON数组
    message_count INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    archived BOOLEAN DEFAULT FALSE
);

CREATE INDEX idx_clusters_updated ON clusters(updated_at DESC);
CREATE INDEX idx_clusters_type ON clusters(cluster_type);

-- ============================================================================
-- Timeline: 集群时间线
-- ============================================================================

CREATE TABLE timeline_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    summary TEXT NOT NULL,
    FOREIGN KEY (cluster_id) REFERENCES clusters(cluster_id),
    FOREIGN KEY (message_id) REFERENCES messages(message_id)
);

CREATE INDEX idx_timeline_cluster ON timeline_entries(cluster_id, timestamp);

-- ============================================================================
-- Tasks: 异步任务追踪
-- ============================================================================

CREATE TABLE tasks (
    task_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,  -- pending/processing/completed/failed
    task_type TEXT NOT NULL,  -- batch_process/single_process
    input_data TEXT,  -- JSON格式
    result_data TEXT,  -- JSON格式
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP,
    completed_at TIMESTAMP
);

CREATE INDEX idx_tasks_status ON tasks(status, created_at);
```

## 4. API设计

### 4.1 Python Library API (主要使用方式)

```python
# ============================================================================
# messageinfra/__init__.py - 主要导出接口
# ============================================================================

from messageinfra.core import MessageInfra
from messageinfra.models import (
    RawMessage, ProcessedMessage, BatchProcessResult,
    MessageInfraConfig, FilterConfig, ClusterConfig,
    SourceType, UrgencyLevel, MessageType
)

__version__ = "0.1.0"
__all__ = [
    "MessageInfra",
    "RawMessage",
    "ProcessedMessage",
    "BatchProcessResult",
    "MessageInfraConfig",
    "FilterConfig",
    "ClusterConfig",
    "SourceType",
    "UrgencyLevel",
    "MessageType",
]

# ============================================================================
# 使用示例
# ============================================================================

"""
基础用法:

```python
import asyncio
from messageinfra import MessageInfra, RawMessage, SourceType

async def main():
    # 初始化
    infra = MessageInfra()
    await infra.initialize()

    # 处理单条信息 (同步模式)
    raw = RawMessage(
        source=SourceType.RSS,
        raw_data={
            "title": "Python 3.13 Released",
            "link": "https://www.python.org/downloads/release/python-3130/",
            "published": "2024-10-01T12:00:00Z",
            "description": "..."
        }
    )

    result = await infra.process(raw)
    print(f"Filtered: {result.filtered}")
    if not result.filtered:
        print(f"Topics: {result.classification.topics}")
        print(f"Summary: {result.summary.oneline}")

    # 批量处理
    messages = [raw1, raw2, raw3, ...]
    batch_result = await infra.process_batch(messages)
    print(f"Processed: {batch_result.processed_count}/{batch_result.total_count}")

    # 异步批量处理
    task_id = await infra.process_batch_async(large_batch)
    # 轮询状态
    while True:
        status = await infra.get_task_status(task_id)
        if status.is_complete:
            result = await infra.get_task_result(task_id)
            break
        await asyncio.sleep(1)

    # 查询集群
    cluster = await infra.get_cluster("cluster_xyz")
    print(f"Cluster: {cluster.title}")
    print(f"Messages: {cluster.message_count}")

    # 搜索历史信息
    results = await infra.search_messages(
        query="Python release",
        time_range="7d",
        filters={"topics": ["technology"]}
    )

    await infra.close()

asyncio.run(main())
```

高级配置:

```python
from messageinfra import MessageInfra, MessageInfraConfig, FilterConfig

config = MessageInfraConfig(
    default_provider="deepseek",
    filter_config=FilterConfig(
        relevance_threshold=0.4,
        whitelist_topics=["python", "ai", "distributed-systems"]
    ),
    sqlite_path="./my_db.db",
    max_batch_size=200
)

infra = MessageInfra(config=config)
```
"""
```

### 4.2 Core Class API

```python
# ============================================================================
# messageinfra/core.py - 核心类定义
# ============================================================================

from typing import List, Optional, Union
from messageinfra.models import *
from messageinfra.runtime import MessageInfraRuntime

class MessageInfra:
    """MessageInfra主类 - 面向用户的API"""

    def __init__(
        self,
        config: Optional[MessageInfraConfig] = None,
        providers: Optional[Dict[str, Any]] = None
    ):
        """
        初始化MessageInfra

        Args:
            config: 系统配置,None则使用默认配置
            providers: LLM provider配置字典,格式同arcana.Runtime
                      例: {"deepseek": {"api_key": "..."}, "openai": {...}}
        """
        self.config = config or MessageInfraConfig()
        self._providers = providers
        self._runtime: Optional[MessageInfraRuntime] = None
        self._initialized = False

    async def initialize(self) -> None:
        """
        初始化运行时环境
        - 创建arcana Runtime
        - 加载工具和agent配置
        - 初始化数据库连接
        - 加载用户偏好到内存
        """
        if self._initialized:
            return

        self._runtime = MessageInfraRuntime(
            config=self.config,
            providers=self._providers
        )
        await self._runtime.initialize()
        self._initialized = True

    async def process(
        self,
        message: RawMessage,
        sync: bool = True
    ) -> Union[ProcessedMessage, str]:
        """
        处理单条信息

        Args:
            message: 原始输入信息
            sync: True=同步等待结果, False=返回task_id

        Returns:
            sync=True: ProcessedMessage
            sync=False: task_id (str)

        Raises:
            RuntimeError: 如果未初始化
            TimeoutError: 如果处理超时(sync=True时)
        """
        self._check_initialized()

        if sync:
            return await self._runtime.process_message(message)
        else:
            return await self._runtime.create_task("single", message)

    async def process_batch(
        self,
        messages: List[RawMessage],
        sync: bool = True
    ) -> Union[BatchProcessResult, str]:
        """
        批量处理信息

        Args:
            messages: 信息列表
            sync: True=同步等待, False=返回task_id

        Returns:
            sync=True: BatchProcessResult
            sync=False: task_id (str)
        """
        self._check_initialized()

        if len(messages) > self.config.max_batch_size:
            raise ValueError(
                f"Batch size {len(messages)} exceeds max {self.config.max_batch_size}"
            )

        if sync:
            return await self._runtime.process_batch(messages)
        else:
            return await self._runtime.create_task("batch", messages)

    async def get_task_status(self, task_id: str) -> TaskStatus:
        """
        查询异步任务状态

        Returns:
            TaskStatus包含: status, progress, estimated_time等
        """
        self._check_initialized()
        return await self._runtime.get_task_status(task_id)

    async def get_task_result(self, task_id: str) -> Union[ProcessedMessage, BatchProcessResult]:
        """
        获取异步任务结果

        Raises:
            TaskNotFoundError: 任务不存在
            TaskNotCompleteError: 任务未完成
        """
        self._check_initialized()
        return await self._runtime.get_task_result(task_id)

    async def get_cluster(self, cluster_id: str) -> Optional[UnifiedView]:
        """获取集群详情"""
        self._check_initialized()
        return await self._runtime.memory.get_cluster(cluster_id)

    async def search_messages(
        self,
        query: str,
        time_range: Optional[str] = None,  # "7d", "30d", "2024-01-01:2024-12-31"
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 50
    ) -> List[ProcessedMessage]:
        """
        搜索历史信息

        Args:
            query: 搜索查询(自然语言或关键词)
            time_range: 时间范围
            filters: 过滤条件,如 {"topics": ["tech"], "urgency": "high"}
            limit: 返回数量限制
        """
        self._check_initialized()
        return await self._runtime.memory.search_messages(
            query, time_range, filters, limit
        )

    async def update_preferences(
        self,
        category: str,  # "topics" / "sources" / "filters"
        preferences: Dict[str, Any]
    ) -> None:
        """更新用户偏好"""
        self._check_initialized()
        await self._runtime.memory.update_preferences(category, preferences)

    async def get_statistics(
        self,
        time_range: Optional[str] = "30d"
    ) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            {
                "total_messages": 1234,
                "filtered_count": 456,
                "topic_distribution": {"tech": 500, "business": 300, ...},
                "source_distribution": {"rss": 800, "telegram": 400, ...},
                "urgency_distribution": {"high": 50, "medium": 400, ...},
                "clusters": {"total": 100, "active": 80}
            }
        """
        self._check_initialized()
        return await self._runtime.memory.get_statistics(time_range)

    async def close(self) -> None:
        """关闭所有资源"""
        if self._runtime:
            await self._runtime.close()
            self._initialized = False

    def _check_initialized(self):
        if not self._initialized:
            raise RuntimeError("MessageInfra not initialized. Call await initialize() first.")

    async def __aenter__(self):
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

# ============================================================================
# 辅助模型
# ============================================================================

class TaskStatus(BaseModel):
    task_id: str
    status: Literal["pending", "processing", "completed", "failed"]
    progress: float = Field(ge=0.0, le=1.0, description="处理进度")
    total_items: Optional[int] = None
    processed_items: Optional[int] = None
    estimated_seconds_remaining: Optional[float] = None
    error_message: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    @property
    def is_complete(self) -> bool:
        return self.status in ["completed", "failed"]
```

### 4.3 HTTP REST API (可选层)

```python
# ============================================================================
# messageinfra/api/server.py - FastAPI服务层
# ============================================================================

from fastapi import FastAPI, HTTPException, BackgroundTasks, Security
from fastapi.security import APIKeyHeader
from messageinfra import MessageInfra, RawMessage
from messageinfra.models import *

app = FastAPI(
    title="MessageInfra API",
    version="0.1.0",
    description="信息过滤、分析和集成服务"
)

# 全局实例
infra: Optional[MessageInfra] = None
api_key_header = APIKeyHeader(name="X-API-Key")

# ============================================================================
# Endpoints
# ============================================================================

@app.on_event("startup")
async def startup():
    global infra
    infra = MessageInfra()
    await infra.initialize()

@app.on_event("shutdown")
async def shutdown():
    if infra:
        await infra.close()

@app.post("/api/v1/process", response_model=ProcessedMessage)
async def process_message(
    message: RawMessage,
    api_key: str = Security(api_key_header)
):
    """处理单条信息 (同步)"""
    try:
        result = await infra.process(message, sync=True)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/process/async", response_model=Dict[str, str])
async def process_message_async(
    message: RawMessage,
    api_key: str = Security(api_key_header)
):
    """处理单条信息 (异步)"""
    task_id = await infra.process(message, sync=False)
    return {"task_id": task_id}

@app.post("/api/v1/batch", response_model=BatchProcessResult)
async def process_batch(
    request: Dict[str, Any],  # {"messages": [...]}
    api_key: str = Security(api_key_header)
):
    """批量处理 (同步)"""
    messages = [RawMessage(**m) for m in request["messages"]]
    result = await infra.process_batch(messages, sync=True)
    return result

@app.post("/api/v1/batch/async", response_model=Dict[str, str])
async def process_batch_async(
    request: Dict[str, Any],
    api_key: str = Security(api_key_header)
):
    """批量处理 (异步)"""
    messages = [RawMessage(**m) for m in request["messages"]]
    task_id = await infra.process_batch(messages, sync=False)
    return {"task_id": task_id}

@app.get("/api/v1/tasks/{task_id}", response_model=TaskStatus)
async def get_task_status(
    task_id: str,
    api_key: str = Security(api_key_header)
):
    """查询任务状态"""
    try:
        status = await infra.get_task_status(task_id)
        return status
    except Exception as e:
        raise HTTPException(status_code=404, detail="Task not found")

@app.get("/api/v1/tasks/{task_id}/result")
async def get_task_result(
    task_id: str,
    api_key: str = Security(api_key_header)
):
    """获取任务结果"""
    try:
        result = await infra.get_task_result(task_id)
        return result
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/api/v1/clusters/{cluster_id}", response_model=UnifiedView)
async def get_cluster(
    cluster_id: str,
    api_key: str = Security(api_key_header)
):
    """获取集群详情"""
    cluster = await infra.get_cluster(cluster_id)
    if not cluster:
        raise HTTPException(status_code=404, detail="Cluster not found")
    return cluster

@app.post("/api/v1/search", response_model=List[ProcessedMessage])
async def search_messages(
    request: Dict[str, Any],  # {"query": "...", "time_range": "7d", ...}
    api_key: str = Security(api_key_header)
):
    """搜索历史信息"""
    results = await infra.search_messages(
        query=request["query"],
        time_range=request.get("time_range"),
        filters=request.get("filters"),
        limit=request.get("limit", 50)
    )
    return results

@app.get("/api/v1/statistics")
async def get_statistics(
    time_range: str = "30d",
    api_key: str = Security(api_key_header)
):
    """获取统计信息"""
    stats = await infra.get_statistics(time_range)
    return stats

@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "version": "0.1.0",
        "initialized": infra is not None and infra._initialized
    }

# ============================================================================
# 启动脚本
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

## 5. 项目目录结构

```
messageinfra/
├── README.md
├── pyproject.toml              # Poetry配置
├── setup.py
├── .env.example                # 环境变量模板
├── .gitignore
│
├── messageinfra/               # 主包
│   ├── __init__.py            # 导出主要API
│   ├── __version__.py
│   │
│   ├── core.py                # MessageInfra主类
│   ├── models.py              # 所有Pydantic模型
│   ├── config.py              # 配置管理
│   │
│   ├── runtime/               # Arcana运行时封装
│   │   ├── __init__.py
│   │   ├── runtime.py         # MessageInfraRuntime
│   │   ├── team.py            # Agent team配置和编排
│   │   └── prompts.py         # 所有agent的prompt模板
│   │
│   ├── agents/                # Agent定义
│   │   ├── __init__.py
│   │   ├── intake.py          # IntakeAgent配置
│   │   ├── filter.py          # FilterAgent配置
│   │   ├── analyzer.py        # AnalyzerAgent配置
│   │   └── integrator.py      # IntegratorAgent配置
│   │
│   ├── tools/                 # Arcana工具实现
│   │   ├── __init__.py
│   │   ├── source_adapter.py  # 信息源适配器工具
│   │   ├── deduplication.py   # 去重工具
│   │   ├── relevance.py       # 相关性评分工具
│   │   ├── classifier.py      # 分类工具
│   │   ├── entity.py          # 实体提取工具
│   │   ├── sentiment.py       # 情感分析工具
│   │   ├── summarizer.py      # 摘要生成工具
│   │   ├── clustering.py      # 聚类工具
│   │   └── memory.py          # 记忆操作工具
│   │
│   ├── adapters/              # 信息源适配器
│   │   ├── __init__.py
│   │   ├── base.py            # BaseAdapter抽象类
│   │   ├── rss.py             # RSS/Atom适配器
│   │   ├── telegram.py        # Telegram适配器
│   │   └── rest_api.py        # 通用REST API适配器
│   │
│   ├── memory/                # 记忆系统
│   │   ├── __init__.py
│   │   ├── manager.py         # MemoryManager统一接口
│   │   ├── working.py         # 工作记忆(内存)
│   │   ├── longterm.py        # 长期记忆(SQLite)
│   │   ├── episodic.py        # 情景记忆(SQLite)
│   │   └── schema.sql         # 数据库schema
│   │
│   ├── api/                   # HTTP API层(可选)
│   │   ├── __init__.py
│   │   ├── server.py          # FastAPI应用
│   │   ├── middleware.py      # 中间件(认证、日志等)
│   │   └── routes/            # API路由
│   │       ├── process.py
│   │       ├── tasks.py
│   │       ├── clusters.py
│   │       └── search.py
│   │
│   └── utils/                 # 工具函数
│       ├── __init__.py
│       ├── hash.py            # 内容哈希/指纹
│       ├── text.py            # 文本处理
│       ├── time.py            # 时间解析
│       └── logger.py          # 日志配置
│
├── tests/                     # 测试
│   ├── __init__.py
│   ├── conftest.py            # pytest配置
│   ├── test_core.py
│   ├── test_agents/
│   │   ├── test_intake.py
│   │   ├── test_filter.py
│   │   ├── test_analyzer.py
│   │   └── test_integrator.py
│   ├── test_tools/
│   ├── test_adapters/
│   ├── test_memory/
│   └── test_api/
│
├── examples/                  # 示例代码
│   ├── basic_usage.py
│   ├── batch_processing.py
│   ├── async_tasks.py
│   ├── custom_config.py
│   ├── openclaw_integration.py
│   └── api_client.py          # HTTP API客户端示例
│
├── docs/                      # 文档
│   ├── architecture.md
│   ├── agent_design.md
│   ├── api_reference.md
│   ├── configuration.md
│   ├── extending.md           # 如何扩展(添加新适配器等)
│   └── deployment.md
│
├── scripts/                   # 工具脚本
│   ├── init_db.py            # 初始化数据库
│   ├── migrate_db.py         # 数据库迁移
│   ├── benchmark.py          # 性能测试
│   └── export_traces.py      # 导出trace日志
│
└── deploy/                    # 部署相关
    ├── Dockerfile
    ├── docker-compose.yml
    ├── systemd/              # systemd服务配置
    │   └── messageinfra.service
    └── kubernetes/           # K8s配置(可选)
        ├── deployment.yaml
        └── service.yaml
```

## 6. 核心实现要点

### 6.1 Runtime初始化流程

```python
# messageinfra/runtime/runtime.py

import arcana
from messageinfra.config import MessageInfraConfig
from messageinfra.memory import MemoryManager
from messageinfra.tools import get_all_tools
from messageinfra.agents import get_agent_configs

class MessageInfraRuntime:
    def __init__(self, config: MessageInfraConfig, providers: Optional[Dict] = None):
        self.config = config
        self._providers = providers or self._load_providers_from_env()
        self.arcana_runtime: Optional[arcana.Runtime] = None
        self.memory: Optional[MemoryManager] = None

    async def initialize(self):
        # 1. 初始化记忆系统
        self.memory = MemoryManager(self.config.sqlite_path)
        await self.memory.initialize()

        # 2. 创建arcana Runtime
        self.arcana_runtime = arcana.Runtime(
            providers=self._providers,
            tools=get_all_tools(self.memory),  # 传入memory以便工具访问
            budget=arcana.Budget(**self.config.agent_budget)
        )

        # 3. 加载用户偏好到工作记忆
        preferences = await self.memory.load_all_preferences()
        # 存入工作记忆供agents使用

    async def process_message(self, raw: RawMessage) -> ProcessedMessage:
        """处理单条信息的完整流程"""
        start_time = time.time()

        # 使用arcana team编排agent流程
        result = await self.arcana_runtime.team(
            goal=f"Process message from {raw.source}",
            agents=get_agent_configs(),  # 返回4个agent的配置
            max_rounds=1,  # 每个agent执行一次
            context={
                "raw_message": raw.model_dump(),
                "config": self.config.model_dump()
            }
        )

        # 解析team结果并构造ProcessedMessage
        processed = self._parse_team_result(result)
        processed.processing_time_ms = (time.time() - start_time) * 1000

        return processed
```

### 6.2 Agent Team编排策略

```python
# messageinfra/agents/__init__.py

import arcana

def get_agent_configs() -> List[arcana.AgentConfig]:
    """返回4个agent的配置,按流水线顺序"""
    return [
        arcana.AgentConfig(
            name="intake",
            prompt=INTAKE_PROMPT,  # from runtime/prompts.py
            tools=["source_adapter_tool"],
            response_format=NormalizedMessage,
            max_iterations=3
        ),
        arcana.AgentConfig(
            name="filter",
            prompt=FILTER_PROMPT,
            tools=["deduplication_tool", "relevance_scorer_tool", "memory_search_tool"],
            response_format=FilterDecision,
            max_iterations=5
        ),
        arcana.AgentConfig(
            name="analyzer",
            prompt=ANALYZER_PROMPT,
            tools=[
                "classifier_tool",
                "entity_extractor_tool",
                "sentiment_analyzer_tool",
                "summarizer_tool"
            ],
            response_format=AnalysisResult,
            max_iterations=8
        ),
        arcana.AgentConfig(
            name="integrator",
            prompt=INTEGRATOR_PROMPT,
            tools=["clustering_tool", "memory_search_tool", "memory_store_tool"],
            response_format=IntegrationResult,
            max_iterations=10
        )
    ]
```

### 6.3 工具实现示例

```python
# messageinfra/tools/relevance.py

import arcana
from typing import Dict, Any, List

@arcana.tool(
    when_to_use="需要评估信息与用户兴趣的相关性时",
    what_to_expect="返回0-1之间的相关性分数",
    failure_meaning="无法评估相关性,可能是输入格式错误或LLM调用失败"
)
def relevance_scorer_tool(
    content: str,
    user_interests: List[str],
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    评估信息相关性

    Args:
        content: 信息内容
        user_interests: 用户兴趣列表(主题标签)
        metadata: 额外元数据(如来源、作者等)

    Returns:
        {
            "relevance_score": 0.75,
            "matched_interests": ["python", "ai"],
            "reason": "内容涉及Python和AI,与用户兴趣高度匹配"
        }
    """
    # 实现: 可以是基于规则的启发式算法 + LLM辅助判断
    # 1. 关键词匹配(快速筛选)
    # 2. 语义相似度(向量嵌入,可用sentence-transformers)
    # 3. LLM最终判断(复杂情况)

    # 简化示例:
    score = 0.0
    matched = []

    content_lower = content.lower()
    for interest in user_interests:
        if interest.lower() in content_lower:
            score += 0.3
            matched.append(interest)

    # 归一化
    score = min(score, 1.0)

    return {
        "relevance_score": score,
        "matched_interests": matched,
        "reason": f"匹配了{len(matched)}个兴趣点: {', '.join(matched)}"
    }

# 类似地实现其他工具...
```

### 6.4 Memory Manager设计

```python
# messageinfra/memory/manager.py

import aiosqlite
from typing import Optional, List, Dict, Any

class MemoryManager:
    """统一的记忆管理接口"""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.working_memory: Dict[str, Any] = {}  # 内存缓存
        self._db: Optional[aiosqlite.Connection] = None

    async def initialize(self):
        """初始化数据库和索引"""
        self._db = await aiosqlite.connect(self.db_path)
        await self._execute_schema()
        await self._create_indexes()

    # ========== Working Memory (内存) ==========

    def set_working(self, key: str, value: Any):
        """设置工作记忆"""
        self.working_memory[key] = value

    def get_working(self, key: str) -> Optional[Any]:
        """获取工作记忆"""
        return self.working_memory.get(key)

    # ========== Long-term Memory (SQLite) ==========

    async def update_preferences(self, category: str, preferences: Dict[str, Any]):
        """更新用户偏好"""
        for key, value in preferences.items():
            await self._db.execute(
                """
                INSERT INTO user_preferences (category, key, value, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(category, key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (category, key, json.dumps(value))
            )
        await self._db.commit()

    async def get_preferences(self, category: str) -> Dict[str, Any]:
        """获取用户偏好"""
        cursor = await self._db.execute(
            "SELECT key, value FROM user_preferences WHERE category = ?",
            (category,)
        )
        rows = await cursor.fetchall()
        return {key: json.loads(value) for key, value in rows}

    async def update_entity(self, entity: Entity):
        """更新实体知识库"""
        await self._db.execute(
            """
            INSERT INTO entities (text, type, metadata, last_seen, mention_count)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP, 1)
            ON CONFLICT(text, type) DO UPDATE SET
                last_seen = CURRENT_TIMESTAMP,
                mention_count = mention_count + 1,
                metadata = excluded.metadata
            """,
            (entity.text, entity.type, json.dumps(entity.metadata))
        )
        await self._db.commit()

    # ========== Episodic Memory (SQLite) ==========

    async def store_message(self, processed: ProcessedMessage):
        """存储处理后的信息"""
        await self._db.execute(
            """
            INSERT INTO messages (
                message_id, source, source_id, content, content_hash,
                title, url, author, timestamp, metadata,
                filtered, filter_reason, relevance_score,
                classification, entities, sentiment, summary, keywords,
                cluster_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                processed.message_id,
                processed.original.source,
                processed.original.source_id,
                processed.original.content,
                self._compute_hash(processed.original.content),
                processed.original.title,
                processed.original.url,
                processed.original.author,
                processed.original.timestamp,
                json.dumps(processed.original.metadata),
                processed.filtered,
                processed.filter_reason,
                # ... 其他字段
            )
        )
        await self._db.commit()

    async def search_messages(
        self,
        query: str,
        time_range: Optional[str],
        filters: Optional[Dict[str, Any]],
        limit: int
    ) -> List[ProcessedMessage]:
        """搜索历史信息"""
        # 实现SQL查询,支持全文搜索和过滤条件
        # 可以使用SQLite的FTS5全文搜索扩展
        pass

    async def get_cluster(self, cluster_id: str) -> Optional[UnifiedView]:
        """获取集群详情"""
        cursor = await self._db.execute(
            "SELECT * FROM clusters WHERE cluster_id = ?",
            (cluster_id,)
        )
        row = await cursor.fetchone()
        if not row:
            return None

        # 获取timeline
        timeline = await self._get_cluster_timeline(cluster_id)

        # 构造UnifiedView
        return UnifiedView(...)

    async def close(self):
        if self._db:
            await self._db.close()
```

## 7. 实现分阶段计划

### Phase 1: 基础框架 (Week 1-2)

**目标**: 建立项目骨架,实现最简单的端到端流程

**任务**:
1. **项目初始化**
   - [ ] 创建目录结构
   - [ ] 配置pyproject.toml (依赖: arcana-agent, fastapi, pydantic, aiosqlite等)
   - [ ] 设置.gitignore, README.md
   - [ ] 配置pytest和pre-commit hooks

2. **数据模型定义**
   - [ ] 实现models.py中所有Pydantic模型
   - [ ] 编写模型单元测试
   - [ ] 创建SQLite schema (schema.sql)

3. **记忆系统基础**
   - [ ] 实现MemoryManager基础类
   - [ ] 实现working memory (内存字典)
   - [ ] 实现SQLite连接和基础CRUD
   - [ ] 数据库初始化脚本

4. **单一Agent测试**
   - [ ] 实现IntakeAgent及其prompt
   - [ ] 实现source_adapter_tool (仅RSS适配器)
   - [ ] 编写arcana Runtime初始化代码
   - [ ] 测试单个agent能否正常运行

**验收标准**:
- 能够通过arcana运行IntakeAgent处理一条RSS信息
- 数据库能够正确初始化和存储数据
- 所有模型通过pydantic验证

---

### Phase 2: Agent Pipeline (Week 3-4)

**目标**: 实现完整的4-agent流水线

**任务**:
1. **FilterAgent实现**
   - [ ] 实现filter agent prompt和配置
   - [ ] 实现deduplication_tool (基于content hash)
   - [ ] 实现relevance_scorer_tool (简单关键词匹配版本)
   - [ ] 实现memory_search_tool (查询用户偏好)
   - [ ] 集成到team中测试

2. **AnalyzerAgent实现**
   - [ ] 实现analyzer agent prompt和配置
   - [ ] 实现classifier_tool (主题/类型/紧急度分类)
   - [ ] 实现entity_extractor_tool (基于spaCy或LLM)
   - [ ] 实现sentiment_analyzer_tool
   - [ ] 实现summarizer_tool (多层次摘要)
   - [ ] 集成到team中测试

3. **IntegratorAgent实现**
   - [ ] 实现integrator agent prompt和配置
   - [ ] 实现clustering_tool (相关性判断和集群管理)
   - [ ] 实现memory_store_tool (存储分析结果)
   - [ ] 实现集群的timeline生成
   - [ ] 集成到team中测试

4. **Team编排**
   - [ ] 实现MessageInfraRuntime.process_message()
   - [ ] 配置agent team的消息传递机制
   - [ ] 实现结果解析和错误处理
   - [ ] 端到端测试完整pipeline

**验收标准**:
- 能够处理一条RSS信息,经过4个agent得到完整的ProcessedMessage
- 信息正确存储到数据库
- 相关信息能够正确聚类

---

### Phase 3: 核心API (Week 5)

**目标**: 实现Python库API和批量处理

**任务**:
1. **核心API实现**
   - [ ] 实现MessageInfra主类
   - [ ] 实现initialize(), process(), close()方法
   - [ ] 实现批量处理process_batch()
   - [ ] 实现配置加载和验证

2. **异步任务系统**
   - [ ] 实现任务表(tasks table)和CRUD
   - [ ] 实现process_async()和process_batch_async()
   - [ ] 实现get_task_status()和get_task_result()
   - [ ] 后台任务执行器(asyncio.create_task)

3. **查询接口**
   - [ ] 实现get_cluster()
   - [ ] 实现search_messages() (基础版,关键词搜索)
   - [ ] 实现get_statistics()
   - [ ] 实现update_preferences()

4. **示例代码**
   - [ ] 编写examples/basic_usage.py
   - [ ] 编写examples/batch_processing.py
   - [ ] 编写examples/async_tasks.py

**验收标准**:
- 用户可以通过`import messageinfra`使用完整功能
- 批量处理100条信息成功
- 异步任务能够正确追踪状态和返回结果

---

### Phase 4: 信息源适配器 (Week 6)

**目标**: 完善3个信息源适配器

**任务**:
1. **RSS/Atom适配器**
   - [ ] 使用feedparser解析RSS/Atom
   - [ ] 处理各种RSS格式变种
   - [ ] 提取完整元数据(作者、图片、标签等)
   - [ ] 单元测试(真实RSS源)

2. **Telegram适配器**
   - [ ] 使用python-telegram-bot或telethon
   - [ ] 支持channel/group消息
   - [ ] 提取媒体文件(图片、文档)
   - [ ] 处理转发和回复链

3. **REST API适配器**
   - [ ] 通用HTTP client (httpx)
   - [ ] 支持JSON/XML响应解析
   - [ ] 支持自定义字段映射配置
   - [ ] 支持分页和批量拉取

4. **适配器注册系统**
   - [ ] 实现adapter registry
   - [ ] 支持动态加载自定义适配器
   - [ ] 编写扩展文档(docs/extending.md)

**验收标准**:
- 能够从真实RSS源拉取并处理信息
- 能够从Telegram bot接收消息并处理
- 能够配置通用REST API作为信息源

---

### Phase 5: HTTP API服务 (Week 7)

**目标**: 实现可选的HTTP服务层

**任务**:
1. **FastAPI应用**
   - [ ] 实现api/server.py基础框架
   - [ ] 实现所有REST endpoints (参考4.3节)
   - [ ] 实现API key认证中间件
   - [ ] 实现请求日志和错误处理

2. **API文档**
   - [ ] 配置OpenAPI自动生成
   - [ ] 添加示例请求/响应
   - [ ] 编写docs/api_reference.md

3. **客户端示例**
   - [ ] 编写examples/api_client.py
   - [ ] 实现Python客户端封装(可选)
   - [ ] curl命令示例

4. **部署配置**
   - [ ] 编写Dockerfile
   - [ ] 编写docker-compose.yml
   - [ ] 编写systemd service配置

**验收标准**:
- FastAPI服务能够启动并响应请求
- 所有endpoints功能正常
- Docker容器能够成功运行服务

---

### Phase 6: 优化与增强 (Week 8-9)

**目标**: 性能优化和功能增强

**任务**:
1. **性能优化**
   - [ ] 实现批量处理的并行化(asyncio.gather)
   - [ ] 添加工作记忆缓存(减少数据库查询)
   - [ ] 优化SQL查询(索引、批量插入)
   - [ ] 基准测试和性能profiling

2. **高级搜索**
   - [ ] 集成SQLite FTS5全文搜索
   - [ ] 实现语义搜索(sentence-transformers + sqlite-vec)
   - [ ] 支持复杂查询条件组合

3. **Trace和监控**
   - [ ] 配置arcana trace日志输出
   - [ ] 实现结构化日志(Python logging)
   - [ ] 实现Prometheus metrics导出(可选)
   - [ ] 编写trace分析脚本

4. **错误处理**
   - [ ] 完善所有异常处理
   - [ ] 实现graceful degradation (LLM失败时降级到规则)
   - [ ] 实现重试机制(LLM调用)
   - [ ] 实现circuit breaker模式

**验收标准**:
- 批量处理100条信息 < 60秒
- 语义搜索能够找到相关信息
- 所有trace日志正确输出
- 错误场景有明确的错误信息和降级方案

---

### Phase 7: 测试与文档 (Week 10)

**目标**: 完善测试覆盖和文档

**任务**:
1. **测试完善**
   - [ ] 单元测试覆盖率 > 80%
   - [ ] 集成测试(完整pipeline)
   - [ ] 端到端测试(真实数据源)
   - [ ] 性能测试和负载测试

2. **文档编写**
   - [ ] 完善README.md (快速开始)
   - [ ] 编写docs/architecture.md
   - [ ] 编写docs/configuration.md
   - [ ] 编写docs/deployment.md
   - [ ] 录制演示视频(可选)

3. **发布准备**
   - [ ] 版本号管理
   - [ ] CHANGELOG.md
   - [ ] 打包测试(pip install)
   - [ ] PyPI发布准备

**验收标准**:
- 所有测试通过,覆盖率 > 80%
- 文档完整,用户可以独立完成部署
- 包能够通过pip安装

---

### Phase 8: OpenClaw集成 (Week 11)

**目标**: 与openclaw系统集成和优化

**任务**:
1. **集成示例**
   - [ ] 编写examples/openclaw_integration.py
   - [ ] 实现openclaw常见使用场景
   - [ ] 优化调用接口(根据openclaw反馈)

2. **实际使用反馈**
   - [ ] 使用真实数据测试
   - [ ] 收集用户反馈
   - [ ] 迭代改进prompt和配置
   - [ ] 优化默认参数

3. **高级特性**
   - [ ] 实现主动学习(根据用户反馈调整过滤规则)
   - [ ] 实现趋势报告生成
   - [ ] 实现周期性摘要(daily/weekly digest)

**验收标准**:
- openclaw能够成功调用messageinfra
- 实际使用场景测试通过
- 用户反馈问题已修复

---

## 8. 技术决策与替代方案

### 8.1 已确定的决策

| 决策点 | 选择 | 理由 |
|--------|------|------|
| Agent框架 | arcana | 项目要求,用户是作者 |
| LLM Provider | DeepSeek (默认) | 成本低,适合个人用户 |
| 数据库 | SQLite | 零依赖,单文件,易部署 |
| API框架 | FastAPI | 异步,性能好,文档自动生成 |
| 部署模式 | Python库优先 | 最高效,适合agent调用 |

### 8.2 待优化的决策

#### 向量搜索
**当前方案**: sqlite-vec扩展
**替代方案**:
- Qdrant/Weaviate (独立向量数据库,更强大但增加依赖)
- FAISS (纯Python,性能好但需手动管理索引)

**建议**: Phase 1-2使用简单的关键词搜索,Phase 6引入sqlite-vec

#### 实体提取
**当前方案**: LLM调用
**替代方案**:
- spaCy (离线,速度快,准确率较高)
- Hugging Face transformers (NER模型,可本地运行)

**建议**: 提供hybrid模式,优先使用spaCy,复杂情况fallback到LLM

#### 聚类算法
**当前方案**: 基于规则 + LLM判断
**替代方案**:
- DBSCAN/HDBSCAN (密度聚类)
- Hierarchical Clustering (层次聚类)
- Community Detection (图算法)

**建议**: Phase 2使用简单规则,Phase 6探索图算法(信息作为节点,相关性作为边)

### 8.3 扩展性考虑

#### 多语言支持
- 当前支持中英文
- 未来可添加语言检测和特定语言模型

#### 实时流处理
- 当前是批量/单条处理
- 未来可集成Apache Kafka或Redis Streams

#### 分布式部署
- 当前单机部署
- 未来可使用Celery + Redis实现分布式任务队列

## 9. 风险与缓解

| 风险 | 可能性 | 影响 | 缓解措施 |
|------|--------|------|----------|
| LLM调用成本超预算 | 中 | 高 | 1. 使用DeepSeek降低成本 2. 实现token budget控制 3. 缓存常见结果 |
| LLM响应慢导致超时 | 高 | 中 | 1. 异步处理模式 2. 超时自动降级到规则 3. 批量处理优化 |
| SQLite性能瓶颈 | 低 | 中 | 1. 优化索引 2. 批量写入 3. 必要时迁移PostgreSQL |
| Agent推理错误 | 中 | 中 | 1. 详细的prompt engineering 2. Few-shot examples 3. 人工审核反馈循环 |
| 过滤误杀重要信息 | 中 | 高 | 1. 降低过滤阈值 2. 白名单机制 3. 提供撤销过滤功能 |
| 记忆系统占用过大 | 低 | 低 | 1. 定期归档旧数据 2. 压缩存储 3. 配置retention policy |

---

**文档版本**: 1.0
**创建日期**: 2026-03-26
**状态**: 待审核
**下一步**: 等待用户反馈,进入Phase 3任务分解
