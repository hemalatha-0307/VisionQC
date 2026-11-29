import { Route, Routes } from 'react-router-dom'
import { AppLayout } from '@/components/layout/AppLayout'
import DashboardPage from '@/pages/DashboardPage'
import InspectPage from '@/pages/InspectPage'
import LotDetailPage from '@/pages/LotDetailPage'
import LotsPage from '@/pages/LotsPage'
import ProductsPage from '@/pages/ProductsPage'
import ReviewPage from '@/pages/ReviewPage'
import ValidationPage from '@/pages/ValidationPage'

export default function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route path="/" element={<DashboardPage />} />
        <Route path="/inspect" element={<InspectPage />} />
        <Route path="/inspect/:inspectionId" element={<InspectPage />} />
        <Route path="/lots" element={<LotsPage />} />
        <Route path="/lots/:lotId" element={<LotDetailPage />} />
        <Route path="/review" element={<ReviewPage />} />
        <Route path="/products" element={<ProductsPage />} />
        <Route path="/validation" element={<ValidationPage />} />
      </Route>
    </Routes>
  )
}
