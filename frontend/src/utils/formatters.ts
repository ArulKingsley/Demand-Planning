export function formatStoreName(storeId: string): string {
    if (!storeId) return storeId;
    const states: Record<string, string> = {
        CA: "California",
        TX: "Texas",
        WI: "Wisconsin"
    };
    const parts = storeId.split('_');
    if (parts.length === 2 && states[parts[0]]) {
        return states[parts[0]] + " - Store " + parts[1];
    }
    return storeId;
}

export function formatCatName(catId: string): string {
    if (!catId) return catId;
    return catId.charAt(0).toUpperCase() + catId.slice(1).toLowerCase();
}

export function formatDeptName(deptId: string): string {
    if (!deptId) return deptId;
    const parts = deptId.split('_');
    if (parts.length === 2) {
        return formatCatName(parts[0]) + " Department " + parts[1];
    }
    return deptId;
}

export function formatItemName(itemId: string): string {
    if (!itemId) return itemId;
    const parts = itemId.split('_');
    if (parts.length === 3) {
        return formatCatName(parts[0]) + " Item " + parts[2] + " (Dept " + parts[1] + ")";
    }
    return itemId;
}
