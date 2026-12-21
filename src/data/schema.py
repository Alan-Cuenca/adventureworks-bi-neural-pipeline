"""What each extract must contain. The validator checks the files against this."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    name: str
    key: tuple[str, ...]
    columns: tuple[str, ...]
    dates: tuple[str, ...] = ()

    @property
    def file_name(self) -> str:
        return f"{self.name}.csv.gz"

    @property
    def sql_name(self) -> str:
        return f"{self.name}.sql"


_SALES = (
    "ProductKey", "PromotionKey", "SalesTerritoryKey", "CurrencyKey", "OrderQuantity", "UnitPrice",
    "UnitPriceDiscountPct", "DiscountAmount", "ProductStandardCost", "TotalProductCost", "SalesAmount",
)

DATASETS = {
    dataset.name: dataset
    for dataset in (
        Dataset(
            "products",
            key=("ProductKey",),
            columns=(
                "ProductKey", "ProductCode", "ProductName", "Subcategory", "Category", "ModelName", "Color",
                "Size", "WeightKg", "StandardCost", "ListPrice", "DealerPrice", "FinishedGoodsFlag",
                "SafetyStockLevel", "ReorderPoint", "DaysToManufacture", "ProductLine", "Class", "Style",
                "StartDate", "EndDate",
            ),
            dates=("StartDate", "EndDate"),
        ),
        Dataset(
            "customers",
            key=("CustomerKey",),
            columns=(
                "CustomerKey", "BirthDate", "Gender", "MaritalStatus", "YearlyIncome", "TotalChildren",
                "NumberChildrenAtHome", "Education", "Occupation", "HouseOwnerFlag", "NumberCarsOwned",
                "CommuteDistance", "DateFirstPurchase", "Country", "StateProvinceCode", "SalesTerritoryKey",
            ),
            dates=("BirthDate", "DateFirstPurchase"),
        ),
        Dataset(
            "resellers",
            key=("ResellerKey",),
            columns=(
                "ResellerKey", "BusinessType", "NumberEmployees", "OrderFrequency", "ProductLine", "AnnualSales",
                "AnnualRevenue", "YearOpened", "Country", "StateProvinceCode", "SalesTerritoryKey",
            ),
        ),
        Dataset(
            "internet_sales",
            key=("SalesOrderNumber", "SalesOrderLineNumber"),
            columns=("SalesOrderNumber", "SalesOrderLineNumber", "OrderDate", "CustomerKey", *_SALES),
            dates=("OrderDate",),
        ),
        Dataset(
            "reseller_sales",
            key=("SalesOrderNumber", "SalesOrderLineNumber"),
            columns=("SalesOrderNumber", "SalesOrderLineNumber", "OrderDate", "ResellerKey", "EmployeeKey", *_SALES),
            dates=("OrderDate",),
        ),
        Dataset(
            "inventory_daily",
            key=("ProductKey", "MovementDate"),
            columns=("ProductKey", "MovementDate", "UnitCost", "UnitsIn", "UnitsOut", "UnitsBalance"),
            dates=("MovementDate",),
        ),
        Dataset(
            "sales_quota",
            key=("EmployeeKey", "QuotaDate"),
            columns=("EmployeeKey", "QuotaDate", "SalesTerritoryKey", "CalendarYear", "CalendarQuarter", "SalesAmountQuota"),
            dates=("QuotaDate",),
        ),
    )
}
