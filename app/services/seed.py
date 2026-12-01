"""Demo data seeding."""

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.enums import OrderStatus
from app.core.time import utcnow
from app.repositories.models import OrderItemRow, OrderRow, ProductRow


async def seed_demo_data(session: AsyncSession) -> None:
    """Insert missing demo rows without changing existing orders or products."""
    now = utcnow()
    products = [
        ProductRow(
            sku="SKU-HEADSET",
            name="降噪耳机 Pro",
            category="数码",
            price_cents=29900,
            inventory=42,
            tags="耳机,降噪",
            description="头戴式主动降噪耳机",
        ),
        ProductRow(
            sku="SKU-MUG-CUSTOM",
            name="定制马克杯",
            category="家居",
            price_cents=3900,
            inventory=200,
            tags="定制,杯子",
            description="支持印字的定制杯，定制商品不适用7天无理由",
        ),
        ProductRow(
            sku="SKU-TEE",
            name="纯棉T恤",
            category="服饰",
            price_cents=7900,
            inventory=0,
            tags="衣服,基础款",
            description="基础纯棉短袖",
        ),
    ]
    for product in products:
        if await session.get(ProductRow, product.sku) is None:
            session.add(product)
    orders = [
        OrderRow(
            order_id="ORD10001",
            user_id="u_demo",
            status=OrderStatus.SHIPPED.value,
            total_cents=29900,
            created_at=now - timedelta(days=3),
            paid_at=now - timedelta(days=3),
            shipped_at=now - timedelta(days=2),
            tracking_no="SF1234567890",
            receiver_city="上海",
        ),
        OrderRow(
            order_id="ORD10002",
            user_id="u_demo",
            status=OrderStatus.DELIVERED.value,
            total_cents=3900,
            created_at=now - timedelta(days=20),
            paid_at=now - timedelta(days=20),
            shipped_at=now - timedelta(days=19),
            delivered_at=now - timedelta(days=12),
            tracking_no="YT998877",
            receiver_city="北京",
        ),
        OrderRow(
            order_id="ORD10003",
            user_id="u_demo",
            status=OrderStatus.PAID.value,
            total_cents=7900,
            created_at=now - timedelta(hours=5),
            paid_at=now - timedelta(hours=5),
            receiver_city="杭州",
        ),
    ]
    for order in orders:
        if await session.get(OrderRow, order.order_id) is None:
            session.add(order)
    items = [
        OrderItemRow(
            order_id="ORD10001",
            sku="SKU-HEADSET",
            name="降噪耳机 Pro",
            quantity=1,
            unit_price_cents=29900,
            customized=False,
        ),
        OrderItemRow(
            order_id="ORD10002",
            sku="SKU-MUG-CUSTOM",
            name="定制马克杯",
            quantity=1,
            unit_price_cents=3900,
            customized=True,
        ),
        OrderItemRow(
            order_id="ORD10003",
            sku="SKU-TEE",
            name="纯棉T恤",
            quantity=1,
            unit_price_cents=7900,
            customized=False,
        ),
    ]
    existing_items = set(
        (await session.execute(select(OrderItemRow.order_id, OrderItemRow.sku))).all()
    )
    session.add_all(item for item in items if (item.order_id, item.sku) not in existing_items)


async def seed_headphone_data(session: AsyncSession) -> None:
    """Insert isolated synthetic WH-CH720N orders; preserve every existing row.

    The amount is a fixture value, not a sale price or refund commitment.
    """
    from app.schemas.support import HEADPHONE_SKU

    if await session.get(ProductRow, HEADPHONE_SKU) is None:
        session.add(
            ProductRow(
                sku=HEADPHONE_SKU,
                name="Sony WH-CH720N（模拟订单商品）",
                category="耳机",
                price_cents=10000,
                inventory=0,
                description="工程演示记录；金额非商品售价或退款承诺。",
                tags="WH-CH720N,演示",
            )
        )
    for order_id, user_id, status in [
        ("ORD72001", "u_demo", OrderStatus.DELIVERED.value),
        ("ORD72002", "u_demo", OrderStatus.SHIPPED.value),
        ("ORD72003", "u_other", OrderStatus.DELIVERED.value),
    ]:
        if await session.get(OrderRow, order_id) is None:
            session.add(
                OrderRow(order_id=order_id, user_id=user_id, status=status, total_cents=10000)
            )
            session.add(
                OrderItemRow(
                    order_id=order_id,
                    sku=HEADPHONE_SKU,
                    name="Sony WH-CH720N（模拟）",
                    quantity=1,
                    unit_price_cents=10000,
                    customized=False,
                )
            )
    await session.flush()
