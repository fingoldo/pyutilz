"""Dash (Plotly) helper utilities: AG Grid Russian localization and role-aware nested-tab construction."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

from typing import Any, Callable, List, Optional, Tuple

try:
    from flask import session  # type: ignore[import-not-found, unused-ignore]  # public re-export; the render path imports it again locally
except ImportError:  # optional extra 'dash': absent in a core-only install
    # Both codes stay: the import-not-found code fires where flask is absent (a core-only install), the no-redef code where mypy sees
    # the flask import bound and the fallback assigns the same name (flask installed, as on the mypy CI leg).
    session = None  # type: ignore[assignment, no-redef]

# ----------------------------------------------------------------------------------------------------------------------------
# Inits
# ----------------------------------------------------------------------------------------------------------------------------

AG_GRID_LOCALE_RU = {
    # Выбор фильтра
    "selectAll": "(Выделить все)",
    "selectAllSearchResults": "(Выделить все результаты поиска)",
    "searchOoo": "Поиск...",
    "blanks": "(Пусто)",
    "noMatches": "Нет совпадений",
    # Числовой фильтр & текстовый фильтр
    "filterOoo": "Фильтрация...",
    "equals": "Равно",
    "notEqual": "Не равно",
    "empty": "Выберите один",
    # Числовой фильтр
    "lessThan": "Меньше, чем",
    "greaterThan": "Больше, чем",
    "lessThanOrEqual": "Меньше или равно",
    "greaterThanOrEqual": "Больше или равно",
    "inRange": "В промежутке",
    "inRangeStart": "от",
    "inRangeEnd": "до",
    # Текстовый фильтр
    "contains": "Содержит",
    "notContains": "Не содержит",
    "startsWith": "Начинается с",
    "endsWith": "Кончается на",
    "blank": "Пустое",
    "notBlank": "Непустое",
    # Фильтр даты
    "dateFormatOoo": "dd-mm-yyyy",
    # Условия фильтрации
    "andCondition": "И",
    "orCondition": "ИЛИ",
    # Кнопки фильтра
    "applyFilter": "Применить",
    "resetFilter": "Сбросить",
    "clearFilter": "Очистить",
    "cancelFilter": "Отменить",
    # Заголовки фильтра
    "textFilter": "Текстовый фильтр",
    "numberFilter": "Числовой фильтр",
    "dateFilter": "Фильтр по дате",
    "setFilter": "Выбрать фильтр",
    # Боковая панель
    "columns": "Столбцы",
    "filters": "Фильтры",
    # Панель инструментов столбцов
    "pivotMode": "Режим сводной таблицы",
    "groups": "Группы строк",
    "rowGroupColumnsEmptyMessage": "Перетащите сюда для группировки по строкам",
    "values": "Значения",
    "valueColumnsEmptyMessage": "Перетащите сюда для агрегации",
    "pivots": "Заголовки столбцов",
    "pivotColumnsEmptyMessage": "Перетащите сюда для задания заголовков столбцам",
    # Заголовок группы столбцов по умолчанию
    "group": "Группа",
    # Другое
    "loadingOoo": "Загрузка...",
    "noRowsToShow": "Нет данных",
    "enabled": "Включено",
    # Меню
    "pinColumn": "Закрепить столбец",
    "pinLeft": "Закрепить слева",
    "pinRight": "Закрепить справа",
    "noPin": "Не закреплять",
    "valueAggregation": "Агрегация по значению",
    "autosizeThiscolumn": "Автоматически задавать размер этого столбца",
    "autosizeAllColumns": "Автоматически задавать размер всем столбцам",
    "groupBy": "Группировать по",
    "ungroupBy": "Разгруппировать по",
    "resetColumns": "Сбросить столбцы",
    "expandAll": "Развернуть все",
    "collapseAll": "Свернуть все",
    "copy": "Копировать",
    "ctrlC": "Ctrl+C",
    "copyWithHeaders": "Копировать с заголовками",
    "paste": "Вставить",
    "ctrlV": "Ctrl+V",
    "export": "Экспорт",
    "csvExport": "Экспорт в CSV (.csv)",
    "excelExport": "Экспорт в Excel (.xlsx)",
    "excelXmlExport": "Экспорт в XML (.xml)",
    # Агрегирование корпоративного меню и строки состояния
    "sum": "Сумма",
    "min": "Минимум",
    "max": "Максимум",
    "none": "Пусто",
    "count": "Количество",
    "avg": "Среднее значение",
    "filteredRows": "Отфильтровано",
    "selectedRows": "Выбрано",
    "totalRows": "Всего строк",
    "totalAndFilteredRows": "Строки",
    "more": "многих",
    "Page Size": "Размер страницы",
    "to": "по",
    "of": "из",
    "page": "Страница",
    "nextPage": "Следующая страница",
    "lastPage": "Последняя страница",
    "firstPage": "Первая страница",
    "previousPage": "Предыдущая страница",
    # Корпоративное меню (графики)
    "pivotChartAndPivotMode": "Сводная диаграмма & режим сведения",
    "pivotChart": "Сводная диаграмма",
    "chartRange": "Диапазон диаграммы",
    "columnChart": "Столбиковая диаграмма",
    "groupedColumn": "Сгруппированная",
    "stackedColumn": "Сложенная",
    "normalizedColumn": "100% Сложенная",
    "barChart": "Панель",
    "groupedBar": "Сгруппированная",
    "stackedBar": "Сложенная",
    "normalizedBar": "100% Сложенная",
    "pieChart": "Круговая диаграмма",
    "pie": "Круговая диаграмма",
    "doughnut": "Кольцевая диаграмма",
    "line": "Линия",
    "xyChart": "X Y (Разброс)",
    "scatter": "Диаграмма рассеяния",
    "bubble": "Пузырьковая диаграмма",
    "areaChart": "Область",
    "area": "Диаграмма с областями",
    "stackedArea": "Сложенная",
    "normalizedArea": "100% Сложенная",
    "histogramChart": "Гистограмма",
    # Графики
    "pivotChartTitle": "Сводная диаграмма",
    "rangeChartTitle": "График диапазона",
    "settings": "Настройки",
    "data": "Данные",
    "format": "Формат",
    "categories": "Категории",
    "defaultCategory": "(Пусто)",
    "series": "Серии",
    "xyValues": "X Y Значения",
    "paired": "Парный режим",
    "axis": "Ось",
    "navigator": "Навигация",
    "color": "Цвет",
    "thickness": "Толщина",
    "xType": "X Тип",
    "automatic": "Автоматически",
    "category": "Категория",
    "number": "Число",
    "time": "Время",
    "xRotation": "X Поворот",
    "yRotation": "Y Поворот",
    "ticks": "Отметки",
    "width": "Ширина",
    "height": "Высота",
    "length": "Длина",
    "padding": "Внутренний отступ",
    "spacing": "Отступ",
    "chart": "Диаграмма",
    "title": "Заголовок",
    "titlePlaceholder": "Заголовок диаграммы - двойной щелчок для редактирования",
    "background": "Фон",
    "font": "Шрифт",
    "top": "Верх",
    "right": "Право",
    "bottom": "Низ",
    "left": "Лево",
    "labels": "Метки",
    "size": "Размер",
    "minSize": "Минимальный размер",
    "maxSize": "Максимальный размер",
    "legend": "Легенда",
    "position": "Позиция",
    "markerSize": "Размер маркера",
    "markerStroke": "Обводка маркера",
    "markerPadding": "Внутренний отступ маркера",
    "itemSpacing": "Расстояние между предметами",
    "itemPaddingX": "Внутренний отступ предмета по X",
    "itemPaddingY": "Внутренний отступ предмета по Y",
    "layoutHorizontalSpacing": "Горизонтальный отступ",
    "layoutVerticalSpacing": "Вертикальный отступ",
    "strokeWidth": "Ширина обводки",
    "offset": "Смещение",
    "offsets": "Смещения",
    "tooltips": "Всплывающие подсказки",
    "callout": "Вызов",
    "markers": "Маркеры",
    "shadow": "Тень",
    "blur": "Размытие",
    "xOffset": "Смещение по X",
    "yOffset": "Смещение по Y",
    "lineWidth": "Ширина линии",
    "normal": "Нормальный",
    "bold": "Жирный",
    "italic": "Наклоненный",
    "boldItalic": "Жирный наклоненный",
    "predefined": "Предопределенный",
    "fillOpacity": "Непрозрачность заливки",
    "strokeOpacity": "Непрозрачность линии",
    "histogramBinCount": "Количество сегментов",
    "columnGroup": "Столбец",
    "barGroup": "Панель",
    "pieGroup": "Круговая",
    "lineGroup": "Линейная",
    "scatterGroup": "X Y (Разброс)",
    "areaGroup": "Зональная",
    "histogramGroup": "Гистограмма",
    "groupedColumnTooltip": "Сгруппированная",
    "stackedColumnTooltip": "Сложенная",
    "normalizedColumnTooltip": "100% Сложенная",
    "groupedBarTooltip": "Сгруппированная",
    "stackedBarTooltip": "Сложенная",
    "normalizedBarTooltip": "100% Сложенная",
    "pieTooltip": "Круговая",
    "doughnutTooltip": "Кольцевая",
    "lineTooltip": "Линейная",
    "groupedAreaTooltip": "Зональная",
    "stackedAreaTooltip": "Сложенная",
    "normalizedAreaTooltip": "100% Сложенная",
    "scatterTooltip": "Рассеяния",
    "bubbleTooltip": "Пузырьковая",
    "histogramTooltip": "Гистограмма",
    "noDataToChart": "Нет данных для представления в виде диаграммы.",
    "pivotChartRequiresPivotMode": "Для сводной диаграммы необходимо включить режим сводной диаграммы.",
    "chartSettingsToolbarTooltip": "Меню",
    "chartLinkToolbarTooltip": "Связать с сеткой",
    "chartUnlinkToolbarTooltip": "Не связывать с сеткой",
    "chartDownloadToolbarTooltip": "Загрузить диаграмму",
    # ARIA
    "ariaHidden": "скрытый",
    "ariaVisible": "видимый",
    "ariaChecked": "проверенный",
    "ariaUnchecked": "непроверенный",
    "ariaIndeterminate": "неопределенный",
    "ariaColumnSelectAll": "Переключить на выделение всех столбцов",
    "ariaInputEditor": "Редактор ввода",
    "ariaDateFilterInput": "Ввод фильтра даты",
    "ariaFilterInput": "Ввод фильтра",
    "ariaFilterColumnsInput": "Ввод фильтра столбцов",
    "ariaFilterValue": "Значение фильтра",
    "ariaFilterFromValue": "Фильтровать от значения",
    "ariaFilterToValue": "Фильтровать до значения",
    "ariaFilteringOperator": "Оператор фильтрации",
    "ariaColumnToggleVisibility": "переключить видимость столбца",
    "ariaColumnGroupToggleVisibility": "переключить видимость группы столбцов",
    "ariaRowSelect": "Нажмите ПРОБЕЛ для выделения данной строки",
    "ariaRowDeselect": "Нажмите ПРОБЕЛ для снятия выделения данной строки",
    "ariaRowToggleSelection": "Нажмите ПРОБЕЛ, чтобы переключить выделение строки",
    "ariaRowSelectAll": "Нажмите ПРОБЕЛ, чтобы переключить выделение всех строк",
    "ariaSearch": "Поиск",
    "ariaSearchFilterValues": "Поиск значений по фильтру",
}


def get_active_tab_var_name(tabsName: str, prefix: str = "tab") -> str:
    """Build the Flask session key used to remember the active tab id for a given tab group."""
    return prefix + "s" + tabsName + "ActiveTab"


def _resolve_current_user(tabsName: str) -> Tuple[bool, Any]:
    """Return ``(False, None)`` for an unauthenticated user, else ``(True, user_or_None)``; ``user`` is None when flask_login is unavailable."""
    # user starts unauthenticated (None), not just unassigned: if flask_login is absent (or
    # there's no request/session context) the except branch below must still leave a defined,
    # falsy-role value for the "any role-restricted tab" check further down -- previously `user`
    # was only ever assigned inside the try block, so that exact (explicitly tolerated) failure
    # path left it unbound, raising NameError the moment a role-restricted tab was reached.
    user = None
    try:
        from flask_login import current_user

        # `is_authenticated` is read BEFORE `user` is bound: the LocalProxy's own attribute access
        # raises outside an app/request context, and binding the proxy first put that raise outside
        # the fallback, so the anonymous view could not render.
        if not current_user.is_authenticated:
            logger.debug("create_tabs(%s): current user is not authenticated, nothing to render", tabsName)
            return False, None
        user = current_user
    except Exception as e:
        # Legitimate best-effort: flask_login may not be installed, or there may be no request/session
        # context (e.g. called outside a Dash callback); tab rendering should proceed either way.
        logger.debug("create_tabs: flask_login current_user check skipped (%s)", e)  # nosec B110
    return True, user


def _unpack_tab_extras(tabClassNames: list) -> Tuple[Any, Any, Any]:
    """Return ``(tabClassName, labelClassName, tabTooltip)`` from the optional trailing tab-spec entries."""
    tabClassName = tabClassNames[0] if len(tabClassNames) > 0 else None
    labelClassName = tabClassNames[1] if len(tabClassNames) > 1 else None
    tabTooltip = tabClassNames[2] if len(tabClassNames) > 2 else None
    return tabClassName, labelClassName, tabTooltip


def _may_see(user: Any, roles: Any, roles_separator: str) -> bool:
    """Whether ``user`` may see a tab that is meant for ``roles``: a list of roles, a string with separators, or None for everybody."""
    if roles is None:
        return True
    if isinstance(roles, str):
        roles = [role.strip() for role in roles.split(roles_separator) if role.strip()]
    return user is not None and user.role in roles


def _build_tab_entries(
    tabsList: list,
    user: Any,
    content: str,
    prefix: str,
    roles_separator: str,
    activeLabelClassName: Optional[str],
    active_tab: str,
) -> Tuple[list, list]:
    """Build the ``dbc.Tab`` headers and tooltips for every tab in ``tabsList`` the current user may see."""
    import dash_bootstrap_components as dbc

    tabs = []
    tooltips = []
    for tab in tabsList:
        tabLabel, tabId, tabUsers, *tabClassNames = tab
        tabClassName, labelClassName, tabTooltip = _unpack_tab_extras(tabClassNames) if tabClassNames else (None, None, None)
        if tabId is None:
            tabId = tabLabel
        if tabLabel is None:
            tabLabel = tabId

        if _may_see(user, tabUsers, roles_separator):

            logger.debug("tabLabel=%s, tabId=%s, tabUsers=%s", tabLabel, tabId, tabUsers)

            tabs.append(
                dbc.Tab(
                    content,
                    label=tabLabel,
                    tab_id=prefix + tabId,
                    tabClassName=tabClassName,
                    # `labelClassName or ""`: an absent value was interpolated straight into the
                    # attribute, emitting the literal CSS class "None " on every such tab.
                    labelClassName=f"{labelClassName or ''} {activeLabelClassName if prefix+tabId==active_tab and activeLabelClassName else ''}".strip(),
                )
            )
            if tabTooltip:
                tooltips.append(dbc.Tooltip(tabTooltip, target=prefix + tabId))
    return tabs, tooltips


def _assemble_tabs(
    tabsName: str,
    tabs: list,
    tooltips: list,
    draw_tab_content_function,
    active_tab: str,
    prefix: str,
    tabsClassName: Optional[str],
    contentClassName: Optional[str],
    use_cardstyle: bool,
    show_loading: bool,
) -> Any:
    """Wrap the tab headers and the active tab's body (optionally in a loading overlay) into the returned container."""
    from dash import html, dcc
    from dash.development.base_component import Component
    import dash_bootstrap_components as dbc

    header = dbc.Tabs(tabs, id=prefix + "s" + tabsName, active_tab=active_tab, className=tabsClassName)  # , card=use_cardstyle : deprecated
    content_div = html.Div(draw_tab_content_function(active_tab), id=prefix + "s" + tabsName + "Content")
    # 2026-08-25: the tab HEADER switches the instant it is clicked, because that is pure
    # client-side state, while the body waits on the callback -- which can be seconds when a tab
    # queries a large database. The user is shown a tab that has visibly switched while still
    # displaying the PREVIOUS tab's content, which reads as "this is the new tab and it looks
    # like the old one" rather than "still loading".
    #
    # dcc.Loading must WRAP the component whose children the callback replaces, so it goes here
    # rather than around the returned content -- by the time the content exists, the wait is over.
    #
    # delay_show suppresses the spinner for callbacks that finish quickly, so tabs that are
    # already fast do not gain a distracting flash.
    body: Component = dcc.Loading(content_div, delay_show=250, overlay_style={"visibility": "visible", "opacity": 0.45}) if show_loading else content_div
    if use_cardstyle:
        data = dbc.Card([dbc.CardHeader(header, className="pt-0"), dbc.CardBody(body, className="px-2 py-0")], className="p-0")
    else:
        data = [header, body]
    data = [*data, *tooltips] if isinstance(data, list) else [data, *tooltips]
    return dbc.Container(data, fluid=True, className=contentClassName)


def create_tabs(
    tabsName: str,
    tabsList: List[Any],
    draw_tab_content_function: Callable[..., Any],
    content: str = "",
    prefix: str = "tab",
    roles_separator: str = ",",
    tabsClassName: Optional[str] = None,
    contentClassName: Optional[str] = None,
    activeLabelClassName: Optional[str] = None,
    use_cardstyle: bool = False,
    show_loading: bool = True,
) -> Any:
    """
    Used for easy creation of tabs in Dash, including nested tabs.
    Expected tabs format: (label:str, tab_id:str, allowed_user_roles:list or str, tabClassName, labelClassName, tabTooltip)

    show_loading wraps the content area in a dcc.Loading overlay (default on). The tab header
    switches instantly on click since that is client-side, while the body waits on the callback --
    without the overlay a slow tab shows the PREVIOUS tab's content under the new tab's header,
    which reads as finished rather than pending. Pass False to opt out.

    The body is drawn only for a tab that the current user may see: when the session remembers another one (the role was taken away, somebody else uses the
    same browser), the first visible tab takes its place. This covers the drawing done here. The callback of the application that answers a click has to check
    the role itself, because a browser can ask it for any tab.

    Args:
        tabsName: name of the tab group; it keys the session entry that remembers the active tab and the component ids.
        tabsList: tab specifications, each ``(label, tab_id, allowed_user_roles, ...)``; an empty list renders nothing.
        draw_tab_content_function: callable receiving the active tab's id and returning that tab's body.
        content: children placed inside every ``dbc.Tab`` of the group.
        prefix: string prepended to tab ids and component ids.
        roles_separator: separator used to split ``allowed_user_roles`` when it is given as a string.
        tabsClassName: CSS class applied to the tab bar.
        contentClassName: CSS class applied to the content container.
        activeLabelClassName: CSS class added to the label of the active tab.
        use_cardstyle: wrap the tab bar and content in a ``dbc.Card``.
        show_loading: wrap the content area in a ``dcc.Loading`` overlay.

    Returns:
        A ``dbc.Container`` with the tab bar and the active tab's body, or ``None`` on any of three
        no-render paths, each logged at DEBUG: ``tabsList`` is empty, the current user is not
        authenticated, or no tab survived the per-tab role filter.
    """
    if session is None:
        raise ImportError("create_tabs needs flask; install the dash extra")

    if not tabsList:
        # Said apart from the case below, in which there are tabs and the role filter leaves none.
        logger.debug("create_tabs(%s): empty tabsList, nothing to render", tabsName)
        return None
    authenticated, user = _resolve_current_user(tabsName)
    if not authenticated:
        return None

    visible = [tab for tab in tabsList if _may_see(user, tab[2], roles_separator)]
    if not visible:
        logger.debug("create_tabs(%s): no tab passed the role filter for the current user, nothing to render", tabsName)
        return None

    # tab[1] is the tab ID; [0] is the LABEL. Seeding the session from the label produced an
    # active_tab value matching no real tab id, so no tab rendered selected, activeLabelClassName
    # never applied, and the content callback ran against a nonexistent id. The label remains the
    # fallback because _build_tab_entries itself defaults a missing id to the label.
    tab_ids = [prefix + (tab[0] if tab[1] is None else tab[1]) for tab in visible]
    varName = get_active_tab_var_name(tabsName, prefix=prefix)
    if session.get(varName) not in tab_ids:
        session[varName] = tab_ids[0]

    active_tab = session[varName]
    tabs, tooltips = _build_tab_entries(visible, user, content, prefix, roles_separator, activeLabelClassName, active_tab)
    return _assemble_tabs(tabsName, tabs, tooltips, draw_tab_content_function, active_tab, prefix, tabsClassName, contentClassName, use_cardstyle, show_loading)
